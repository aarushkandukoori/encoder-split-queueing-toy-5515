"""Toy tandem-queue model of multimodal request serving.

This is a toy illustration on synthetic data. It is inspired by Socek et al.,
Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in
Dynamo for Multimodal Inference (arXiv:2612.15515). Every number below is a
made-up toy parameter, not a measurement from any real system or paper.

Each synthetic request carries 1 to 4 images. Time to first token (TTFT) here is
the time from arrival until prefill finishes. Decode, batching and multiple
workers per stage are left out on purpose so the queueing mechanism stays visible.

Two layouts are modelled, each as first-come-first-served queues:
  shared: one accelerator runs image encoding and then prefill for each request.
  split:  a separate, slower encoder device runs encoding, the embeddings cross a
          serialized link, then the main accelerator runs prefill only.

Only the Python standard library is used.
"""

import random

ENCODE_MS_PER_IMAGE = 40.0   # encode time per image on the main accelerator (toy)
PREFILL_BASE_MS = 50.0       # prefill time for the text part of a prompt (toy)
PREFILL_MS_PER_IMAGE = 15.0  # extra prefill time per image worth of visual tokens (toy)
ENCODER_SLOWDOWN = 1.25      # the separate encoder device is 25 percent slower (toy)
JITTER_SIGMA = 0.2           # lognormal spread of every service time
MEAN_IMAGES = 2.5            # image count is uniform on 1..4
N_REQUESTS = 20000           # requests simulated per arrival rate
WARMUP = 1000                # first requests dropped before computing percentiles


def make_trace(rate_rps, seed=7, n=N_REQUESTS):
    """Build a synthetic request trace with Poisson arrivals.

    Returns a list of (arrival_ms, images, encode_jitter, prefill_jitter).
    The same seed is used at every rate, so traces at different rates differ only
    by a time scaling. These common random numbers keep the curves smooth.
    """
    rng = random.Random(seed)
    mu = -0.5 * JITTER_SIGMA ** 2  # gives the jitter factor a mean of 1
    t = 0.0
    trace = []
    for _ in range(n):
        t += rng.expovariate(1.0) * 1000.0 / rate_rps
        images = rng.randint(1, 4)
        j_enc = rng.lognormvariate(mu, JITTER_SIGMA)
        j_pre = rng.lognormvariate(mu, JITTER_SIGMA)
        trace.append((t, images, j_enc, j_pre))
    return trace


def encode_ms(images, jitter, slowdown=1.0):
    """Encode service time in ms for one request."""
    return slowdown * ENCODE_MS_PER_IMAGE * images * jitter


def prefill_ms(images, jitter):
    """Prefill service time in ms for one request."""
    return (PREFILL_BASE_MS + PREFILL_MS_PER_IMAGE * images) * jitter


def ttft_shared(trace):
    """TTFT per request when one accelerator does encode and then prefill."""
    busy_until = 0.0
    out = []
    for arrival, images, j_enc, j_pre in trace:
        start = max(arrival, busy_until)
        busy_until = start + encode_ms(images, j_enc) + prefill_ms(images, j_pre)
        out.append(busy_until - arrival)
    return out


def ttft_split(trace, link_ms_per_image):
    """TTFT per request for the split layout.

    Three FCFS stages in series: slower encoder device, a serialized transfer
    link (its time grows with the number of images), and prefill on the main
    accelerator. Every stage keeps arrival order, so one pass is enough.
    """
    enc_free = 0.0
    link_free = 0.0
    pd_free = 0.0
    out = []
    for arrival, images, j_enc, j_pre in trace:
        enc_free = max(arrival, enc_free) + encode_ms(images, j_enc, ENCODER_SLOWDOWN)
        link_free = max(enc_free, link_free) + link_ms_per_image * images
        pd_free = max(link_free, pd_free) + prefill_ms(images, j_pre)
        out.append(pd_free - arrival)
    return out


def percentile(values, q):
    """Linear-interpolated percentile, q in [0, 1]."""
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def p90_ttft(ttfts):
    """P90 TTFT in ms after dropping warmup requests."""
    return percentile(ttfts[WARMUP:], 0.90)


def capacity_shared_rps():
    """Analytic max throughput of the shared layout (1 / mean service time)."""
    mean_ms = (ENCODE_MS_PER_IMAGE * MEAN_IMAGES + PREFILL_BASE_MS
               + PREFILL_MS_PER_IMAGE * MEAN_IMAGES)
    return 1000.0 / mean_ms


def capacity_split_rps(link_ms_per_image):
    """Analytic max throughput of the split layout, set by its slowest stage."""
    stage_means = [
        ENCODER_SLOWDOWN * ENCODE_MS_PER_IMAGE * MEAN_IMAGES,
        link_ms_per_image * MEAN_IMAGES,
        PREFILL_BASE_MS + PREFILL_MS_PER_IMAGE * MEAN_IMAGES,
    ]
    return 1000.0 / max(stage_means)
