// ---- k2.rs (dispatch) -------------------------------------------------------
//
// The three passes that sort flat `(token, slot)` ids into per-expert runs
// padded to whole tiles, on the device: counts, run starts and tile owners,
// then the ids in their original order. The rest of k2.rs is K2-Horizon's
// own and is not rendered here.

// Pass one: how many of this lane's contiguous slice of the flat ids route
// to this block's expert.
extern "C" __global__ void k2_dispatch_count(const i32* ids, i32* counts, i32 pairs) {
  i32 e = (i32)blockIdx.x;
  i32 t = (i32)threadIdx.x;
  i32 chunk = (pairs + 127) / 128;
  i32 end = (t + 1) * chunk < pairs ? (t + 1) * chunk : pairs;
  i32 n = 0;
  for (i32 f = t * chunk; f < end; f += 1) {
    n += (i32)(ids[f] == e);
  }
  counts[e * 128 + t] = n;
}

// Pass two: each expert's padded run start, and the owner of every tile
// (-1 for an unused one). One thread per expert.
extern "C" __global__ void k2_dispatch_prefix(
    const i32* counts, i32* starts, i32* owners, i32 experts, i32 capacity, i32 tile) {
  __shared__ i32 TOTALS[128];
  i32 t = (i32)threadIdx.x;
  i32 n = 0;
  if (t < experts) {
    for (i32 j = 0; j < 128; j += 1) {
      n += counts[t * 128 + j];
    }
  }
  TOTALS[t] = (n + tile - 1) / tile * tile;
  for (i32 b = t; b < capacity; b += 128) {
    owners[b] = -1;
  }
  __syncthreads();
  i32 start = 0;
  for (i32 e = 0; e < t; e += 1) {
    start += TOTALS[e];
  }
  if (t < experts) {
    starts[t] = start;
    i32 end = start + TOTALS[t];
    for (i32 f = start; f < end; f += tile) {
      owners[f / tile] = t;
    }
  }
}

// Pass three: this expert's flat ids in their original order from its run
// start, then the run padded to a whole tile with `pairs`.
extern "C" __global__ void k2_dispatch_gather(
    const i32* ids, const i32* counts, const i32* starts, i32* sorted, i32 pairs, i32 tile) {
  __shared__ i32 PREFIX[128];
  i32 e = (i32)blockIdx.x;
  i32 t = (i32)threadIdx.x;
  i32 chunk = (pairs + 127) / 128;
  i32 own = counts[e * 128 + t];
  PREFIX[t] = own;
  __syncthreads();
  for (i32 d = 1; d < 128; d *= 2) {
    i32 v = t >= d ? PREFIX[t - d] : 0;
    __syncthreads();
    PREFIX[t] += v;
    __syncthreads();
  }
  i32 total = PREFIX[127];
  i32 start = starts[e];
  i32 cursor = start + PREFIX[t] - own;
  i32 end = (t + 1) * chunk < pairs ? (t + 1) * chunk : pairs;
  for (i32 f = t * chunk; f < end; f += 1) {
    if (ids[f] == e) {
      sorted[cursor] = f;
      cursor += 1;
    }
  }
  i32 padded = (total + tile - 1) / tile * tile;
  for (i32 f = total + t; f < padded; f += 128) {
    sorted[start + f] = pairs;
  }
}
