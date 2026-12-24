use super::*;
use crate::serving::worker::DeviceId;

/// An idle worker that would compute for `seconds`.
fn candidate(id: u32, seconds: f64) -> Candidate {
    Candidate {
        worker: WorkerId(id),
        devices: DeviceId::cuda(id as usize).into(),
        resume: 0,
        from: Resume::Kept,
        seconds,
        room: true,
        sessions: 0,
        refusal: None,
    }
}

#[test]
fn an_empty_fleet_is_distinguishable_from_a_saturated_one() {
    // The caller must be able to tell "misconfigured" from "busy": one is
    // a failure, the other means queue and retry.
    assert_eq!(choose(&[]), Err(RoutingError::NoWorkers));
    let full = Candidate {
        refusal: Some(AdmissionError::WaitingQueueFull { capacity: 12 }),
        ..candidate(0, 0.1)
    };
    assert_eq!(choose(&[full]), Err(RoutingError::AllWorkersSaturated));
}

#[test]
fn the_first_token_soonest_wins() {
    let c = [candidate(0, 9.0), candidate(1, 0.4), candidate(2, 5.0)];
    assert_eq!(choose(&c), Ok(1));
}

#[test]
fn a_worker_that_holds_the_prompt_loses_once_it_is_busier_than_that_is_worth() {
    // It would answer in half a second but for ten seconds of other work;
    // computing the whole prompt elsewhere takes six.
    let holds = Candidate {
        resume: 20_000,
        sessions: 2,
        ..candidate(0, 10.5)
    };
    assert_eq!(choose(&[holds.clone(), candidate(1, 6.0)]), Ok(1));
    let less_busy = Candidate {
        seconds: 4.0,
        ..holds
    };
    assert_eq!(choose(&[less_busy, candidate(1, 6.0)]), Ok(0));
}

#[test]
fn between_estimates_alike_the_worker_with_fewer_requests_wins() {
    let busy = |id, seconds| Candidate {
        sessions: 1,
        ..candidate(id, seconds)
    };
    assert_eq!(choose(&[busy(0, 1.00), candidate(1, 1.03)]), Ok(1));
    assert_eq!(choose(&[busy(0, 0.01), candidate(1, 0.03)]), Ok(1));
    assert_eq!(choose(&[busy(0, 1.0), candidate(1, 1.5)]), Ok(0));
    // Alike in everything: the first, every time.
    assert_eq!(choose(&[candidate(0, 1.0), candidate(1, 1.0)]), Ok(0));
}

#[test]
fn between_workers_alike_the_card_that_has_the_caches_wins() {
    let copied = Candidate {
        resume: 4096,
        from: Resume::Snapshot { copied: true },
        ..candidate(0, 0.50)
    };
    let has = Candidate {
        resume: 4096,
        from: Resume::Snapshot { copied: false },
        ..candidate(1, 0.52)
    };
    assert_eq!(choose(&[copied.clone(), has.clone()]), Ok(1));
    // With one request more it is the slower of the two from here on.
    let busier = Candidate { sessions: 1, ..has };
    assert_eq!(choose(&[copied, busier]), Ok(0));
}

#[test]
fn a_worker_without_room_is_only_for_when_none_has_any() {
    let full = |id, seconds| Candidate {
        room: false,
        sessions: 3,
        ..candidate(id, seconds)
    };
    assert_eq!(choose(&[full(0, 0.2), candidate(1, 20.0)]), Ok(1));
    assert_eq!(choose(&[full(0, 3.0), full(1, 0.8)]), Ok(1));
}

#[test]
fn the_log_says_what_each_worker_had() {
    let c = [
        Candidate {
            resume: 900,
            ..candidate(0, 0.1)
        },
        Candidate {
            resume: 512,
            from: Resume::Snapshot { copied: true },
            ..candidate(1, 0.4)
        },
        Candidate {
            room: false,
            ..candidate(2, 7.0)
        },
    ];
    assert_eq!(
        explain(&c, 1000),
        "worker0 holds 900 of 1000, 0.10 s; worker1 restores 512 of 1000, 0.40 s; \
         worker2 holds none, full, 7.00 s"
    );
}
