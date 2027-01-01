//! What a page-locked buffer does when the runtime will not say that a copy is
//! over, which no runtime can be asked to do: against one of this file's own,
//! whose copies run when something that covers them is waited for and not
//! before. No device.

use std::cell::{Cell, RefCell};
use std::sync::atomic::AtomicBool;

use super::*;

const WHOLE: [u32; 4] = [1, 2, 3, 4];
const BYTES: usize = size_of_val(&WHOLE);
/// What the runtime's memory holds when it is handed over.
const GARBAGE: u32 = 0xA5A5_A5A5;
const REFUSED: HipStatus = 999;

/// The runtime of a test, which is a thread.
#[derive(Default)]
struct Runtime {
    record_fails: Cell<bool>,
    stream_wait_fails: Cell<bool>,
    event_wait_fails: Cell<bool>,
    /// Copies submitted that have not run, as destination, source and bytes.
    under_way: RefCell<Vec<(usize, usize, usize)>>,
    /// How many of them the event was recorded after.
    recorded: Cell<usize>,
    frees: Cell<usize>,
}

thread_local! {
    static RUNTIME: Runtime = Runtime::default();
}

fn status(refused: bool) -> HipStatus {
    if refused { REFUSED } else { sys::HIP_SUCCESS }
}

impl Runtime {
    /// How many copies have not run.
    fn waiting(&self) -> usize {
        self.under_way.borrow().len()
    }

    /// The first `n` copies are over.
    fn run(&self, n: usize) {
        for (dst, src, bytes) in self.under_way.borrow_mut().drain(..n) {
            // SAFETY: what the copy was submitted with, which its submitter
            // keeps alive until it has run.
            unsafe { core::ptr::copy(src as *const u8, dst as *mut u8, bytes) };
        }
        self.recorded.set(self.recorded.get().saturating_sub(n));
    }
}

unsafe extern "C" fn set_device(_: c_int) -> HipStatus {
    sys::HIP_SUCCESS
}

unsafe extern "C" fn event_create(event: *mut sys::RawEvent, _: c_uint) -> HipStatus {
    // SAFETY: the caller's out-pointer. Nothing follows the handle.
    unsafe { event.write(core::ptr::dangling_mut()) };
    sys::HIP_SUCCESS
}

unsafe extern "C" fn event_destroy(_: sys::RawEvent) -> HipStatus {
    sys::HIP_SUCCESS
}

unsafe extern "C" fn event_record(_: sys::RawEvent, _: sys::RawStream) -> HipStatus {
    RUNTIME.with(|r| {
        if !r.record_fails.get() {
            r.recorded.set(r.waiting());
        }
        status(r.record_fails.get())
    })
}

unsafe extern "C" fn event_synchronize(_: sys::RawEvent) -> HipStatus {
    RUNTIME.with(|r| {
        if !r.event_wait_fails.get() {
            r.run(r.recorded.get());
        }
        status(r.event_wait_fails.get())
    })
}

unsafe extern "C" fn stream_wait(_: sys::RawStream, _: sys::RawEvent, _: c_uint) -> HipStatus {
    sys::HIP_SUCCESS
}

unsafe extern "C" fn stream_synchronize(_: sys::RawStream) -> HipStatus {
    RUNTIME.with(|r| {
        if !r.stream_wait_fails.get() {
            r.run(r.waiting());
        }
        status(r.stream_wait_fails.get())
    })
}

unsafe extern "C" fn host_malloc(ptr: *mut *mut c_void, bytes: usize, _: c_uint) -> HipStatus {
    let memory = vec![GARBAGE; bytes.div_ceil(size_of::<u32>())].leak();
    // SAFETY: the caller's out-pointer.
    unsafe { ptr.write(memory.as_mut_ptr().cast()) };
    sys::HIP_SUCCESS
}

unsafe extern "C" fn host_free(_: *mut c_void) -> HipStatus {
    RUNTIME.with(|r| r.frees.set(r.frees.get() + 1));
    sys::HIP_SUCCESS
}

unsafe extern "C" fn memcpy(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    _: c_int,
    _: sys::RawStream,
) -> HipStatus {
    RUNTIME.with(|r| {
        r.under_way
            .borrow_mut()
            .push((dst as usize, src as usize, bytes))
    });
    sys::HIP_SUCCESS
}

/// The default stream of the runtime's device, and a buffer of [`WHOLE`]'s
/// length.
fn open() -> (Arc<HipStream>, HipHostBuffer<u32>) {
    let mut api = sys::Hip::absent();
    api.hipSetDevice = set_device;
    api.hipEventCreateWithFlags = event_create;
    api.hipEventDestroy = event_destroy;
    api.hipEventRecord = event_record;
    api.hipEventSynchronize = event_synchronize;
    api.hipStreamWaitEvent = stream_wait;
    api.hipStreamSynchronize = stream_synchronize;
    api.hipHostMalloc = host_malloc;
    api.hipHostFree = host_free;
    api.hipMemcpyAsync = memcpy;
    let device = HipDevice {
        api: Box::leak(Box::new(api)),
        ordinal: 0,
    };
    let stream = HipStream {
        context: Arc::new(device),
        device,
        raw: core::ptr::null_mut(),
        capturing: AtomicBool::new(false),
    };
    // SAFETY: read only as the contract lets it be.
    let buffer = unsafe { Hip::alloc_host(&stream.context, WHOLE.len()) }.expect("host memory");
    (Arc::new(stream), buffer)
}

/// Submit a copy of `from` over the front of the buffer.
fn copy_in(
    stream: &Arc<HipStream>,
    from: &'static [u32],
    buffer: &mut HipHostBuffer<u32>,
) -> Result<(), HipError> {
    let src = DeviceAddress::from_raw(from.as_ptr() as u64);
    // SAFETY: a static is good for as long as the copy takes.
    unsafe { Hip::copy_to_pinned_raw(stream, src, buffer, 0, size_of_val(from)) }
}

/// Submit a copy of the whole buffer to memory that is never freed.
fn copy_out(
    stream: &Arc<HipStream>,
    buffer: &HipHostBuffer<u32>,
) -> (Result<(), HipError>, *const u32) {
    let to = vec![0u32; WHOLE.len()].leak().as_mut_ptr();
    let dst = DeviceAddress::from_raw(to as u64);
    // SAFETY: as above.
    let submitted = unsafe { Hip::copy_from_pinned_raw(stream, buffer, 0, dst, BYTES) };
    (submitted, to)
}

const NOT_RECORDED: HipError = HipError::Call {
    call: "hipEventRecord",
    status: REFUSED,
};

#[test]
fn a_recorded_copy_is_waited_for_and_then_read() {
    let (stream, mut buffer) = open();
    copy_in(&stream, &WHOLE, &mut buffer).expect("submitted");
    RUNTIME.with(|r| assert_eq!(r.waiting(), 1));
    assert_eq!(Hip::host_slice(&buffer).expect("waited for"), WHOLE);

    let (submitted, to) = copy_out(&stream, &buffer);
    submitted.expect("submitted");
    drop(buffer);
    // SAFETY: never freed, and no copy is left to write it.
    assert_eq!(unsafe { to.cast::<[u32; 4]>().read() }, WHOLE);
    RUNTIME.with(|r| assert_eq!(r.frees.get(), 1));
}

/// The copy is under way though the event is not recorded: the stream is
/// waited for, and the buffer goes on being one.
#[test]
fn a_copy_that_is_not_recorded_is_over_when_the_error_returns() {
    for from in [&WHOLE[..], &WHOLE[..2]] {
        let (stream, mut buffer) = open();
        RUNTIME.with(|r| r.record_fails.set(true));
        assert_eq!(copy_in(&stream, from, &mut buffer), Err(NOT_RECORDED));
        RUNTIME.with(|r| assert_eq!(r.waiting(), 0, "left under way"));
        let after = Hip::host_slice(&buffer).expect("nothing to wait for");
        assert!(!after.contains(&GARBAGE), "{after:?} was never written");

        assert_eq!(copy_out(&stream, &buffer).0, Err(NOT_RECORDED));
        RUNTIME.with(|r| assert_eq!(r.waiting(), 0, "left under way"));

        RUNTIME.with(|r| r.record_fails.set(false));
        copy_in(&stream, &WHOLE, &mut buffer).expect("submitted");
        assert_eq!(Hip::host_slice(&buffer).expect("waited for"), WHOLE);
        let frees = RUNTIME.with(|r| r.frees.get());
        drop(buffer);
        RUNTIME.with(|r| assert_eq!(r.frees.get(), frees + 1));
    }
}

/// Nothing says the copy is over, now or later.
#[test]
fn a_copy_nothing_can_wait_for_leaves_its_buffer_to_no_one() {
    for into in [true, false] {
        let (stream, mut buffer) = open();
        RUNTIME.with(|r| {
            r.record_fails.set(true);
            r.stream_wait_fails.set(true);
        });
        let submitted = match into {
            true => copy_in(&stream, &WHOLE, &mut buffer),
            false => copy_out(&stream, &buffer).0,
        };
        assert_eq!(submitted, Err(NOT_RECORDED));

        // The runtime is well again, and still has not run it.
        RUNTIME.with(|r| {
            r.record_fails.set(false);
            r.stream_wait_fails.set(false);
            assert_eq!(r.waiting(), 1);
        });
        const REFUSAL: HipError = HipError::HostBufferInFlight;
        assert_eq!(Hip::host_slice(&buffer).err(), Some(REFUSAL));
        assert_eq!(Hip::host_slice_mut(&mut buffer).err(), Some(REFUSAL));
        assert_eq!(Hip::host_fill(&mut buffer, &WHOLE), Err(REFUSAL));
        assert_eq!(copy_in(&stream, &WHOLE, &mut buffer), Err(REFUSAL));
        assert_eq!(copy_out(&stream, &buffer).0, Err(REFUSAL));
        drop(buffer);
        RUNTIME.with(|r| {
            assert_eq!(r.waiting(), 1, "no copy was added");
            assert_eq!(r.frees.get(), 0, "freed under a copy");
            r.run(1);
        });
    }
}

#[test]
fn memory_whose_event_cannot_be_waited_for_is_not_freed() {
    let (stream, mut buffer) = open();
    copy_in(&stream, &WHOLE, &mut buffer).expect("submitted");
    RUNTIME.with(|r| r.event_wait_fails.set(true));
    assert!(Hip::host_slice(&buffer).is_err());
    drop(buffer);
    RUNTIME.with(|r| {
        assert_eq!(r.waiting(), 1);
        assert_eq!(r.frees.get(), 0, "freed under a copy");
    });
}
