| run | middle context, tokens | requests | tokens generated | decode s | tok/s | ms a token |
|---|---|---:|---:|---:|---:|---:|
| o5new | under 3,000 | 11 | 724 | 37.6 | 19.24 | 51.99 |
| o5new | 3,000 to 4,500 | 16 | 3671 | 193.2 | 19.00 | 52.62 |
| o5new | 4,500 to 6,000 | 16 | 6345 | 339.5 | 18.69 | 53.50 |
| o5new | 6,000 to 8,000 | 10 | 6028 | 326.3 | 18.47 | 54.13 |
| o5new | 8,000 and over | 3 | 3525 | 200.0 | 17.63 | 56.74 |
| o5new | **all** | 56 | 20293 | 1096.6 | **18.51** | 54.04 |
| o5ref | under 3,000 | 11 | 725 | 37.5 | 19.35 | 51.67 |
| o5ref | 3,000 to 4,500 | 12 | 2497 | 130.9 | 19.08 | 52.42 |
| o5ref | 4,500 to 6,000 | 15 | 10559 | 563.1 | 18.75 | 53.33 |
| o5ref | 6,000 to 8,000 | 11 | 2704 | 145.8 | 18.54 | 53.93 |
| o5ref | 8,000 and over | 8 | 5214 | 291.4 | 17.90 | 55.88 |
| o5ref | **all** | 57 | 21699 | 1168.6 | **18.57** | 53.86 |

At the same mix of contexts (the 5 buckets every run decoded in, weighted by the 41,992 tokens all runs generated there: under 3,000 3.5 %, 3,000 to 4,500 14.7 %, 4,500 to 6,000 40.3 %, 6,000 to 8,000 20.8 %, 8,000 and over 20.8 %):

| run | ms a token at the same mix | tok/s at the same mix |
|---|---:|---:|
| o5new | 54.12 | 18.48 |
| o5ref | 53.79 | 18.59 |
