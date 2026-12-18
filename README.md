# Toy queueing model of image encoder splitting for multimodal serving

A tandem-queue toy on synthetic requests shows that moving image encoding to a separate, slower device adds a little latency at light load but moves the request rate where queueing makes time to first token climb, and that embedding transfer cost shifts both effects.

Inspired by Socek et al., Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in Dynamo for Multimodal Inference (arXiv:2612.15515). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/encoder-split-queueing-toy-5515/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| P90 first-token time, light load, shared device (ms) | 297.4 |
| P90 first-token time, light load, split fast link (ms) | 345.4 |
| P90 first-token time, light load, split slow link (ms) | 551.3 |
| P90 first-token time at 5 req/s, shared device (ms) | 4032.2 |
| P90 first-token time at 5 req/s, split fast link (ms) | 630.1 |
| P90 first-token time at 5 req/s, split slow link (ms) | 1002.2 |
| Rate where P90 doubles, shared device (req/s) | 3.0 |
| Rate where P90 doubles, split fast link (req/s) | 5.5 |
| Rate where P90 doubles, split slow link (req/s) | 5.5 |
| Bottleneck rate, shared device (req/s) | 5.33 |
| Bottleneck rate, split fast link (req/s) | 8.0 |
| Bottleneck rate, split slow link (req/s) | 7.14 |

- At light load (0.5 requests per second), splitting did not make first tokens faster. P90 time to first token was 297 ms for the shared accelerator, 345 ms for the split layout with a fast link and 551 ms with a slow link.
- At 5 requests per second, the shared accelerator's P90 rose to 4032 ms, while the split layouts stayed at 630 ms (fast link) and 1002 ms (slow link).
- P90 first passed twice its light-load value at 3 requests per second for the shared accelerator and at 5.5 requests per second for both split layouts.
- The analytic bottleneck rate was 5.33 requests per second for the shared accelerator, 8.00 for the split layout with a fast link and 7.14 with a slow link. So in this toy, the slow embedding link lowered the ceiling and added light-load latency.

## Limits

- All requests are synthetic and come from one fixed seed. Service times, link speeds and the 25 percent encoder slowdown are made-up toy settings, not measurements of any real system.
- This is a simple first-come-first-served tandem queue. It does not use the paper's data, models or hardware, and it is not a test of their method.
- Only one sweep of arrival rates was run, so the numbers carry no error bars.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
