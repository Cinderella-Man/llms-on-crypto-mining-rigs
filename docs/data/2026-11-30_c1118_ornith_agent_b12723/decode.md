| run | middle context, tokens | requests | tokens generated | decode s | tok/s | ms a token |
|---|---|---:|---:|---:|---:|---:|
| o5new | under 3,000 | 12 | 795 | 41.3 | 19.25 | 51.94 |
| o5new | 3,000 to 4,500 | 17 | 4054 | 213.4 | 19.00 | 52.64 |
| o5new | 4,500 to 6,000 | 17 | 7304 | 390.9 | 18.69 | 53.52 |
| o5new | 6,000 to 8,000 | 14 | 7039 | 381.2 | 18.47 | 54.15 |
| o5new | 8,000 and over | 3 | 3525 | 200.0 | 17.63 | 56.74 |
| o5new | **all** | 63 | 22717 | 1226.7 | **18.52** | 54.00 |
| o5ref | under 3,000 | 12 | 796 | 41.1 | 19.37 | 51.63 |
| o5ref | 3,000 to 4,500 | 13 | 2619 | 137.3 | 19.08 | 52.42 |
| o5ref | 4,500 to 6,000 | 18 | 11467 | 611.3 | 18.76 | 53.31 |
| o5ref | 6,000 to 8,000 | 11 | 2704 | 145.8 | 18.54 | 53.93 |
| o5ref | 8,000 and over | 11 | 15905 | 899.6 | 17.68 | 56.56 |
| o5ref | **all** | 65 | 33491 | 1835.1 | **18.25** | 54.79 |

At the same mix of contexts (the 5 buckets every run decoded in, weighted by the 56,208 tokens all runs generated there: under 3,000 2.8 %, 3,000 to 4,500 11.9 %, 4,500 to 6,000 33.4 %, 6,000 to 8,000 17.3 %, 8,000 and over 34.6 %):

| run | ms a token at the same mix | tok/s at the same mix |
|---|---:|---:|
| o5new | 54.59 | 18.32 |
| o5ref | 54.39 | 18.39 |
