### The work of each run

Prompt tokens read: the prompt tokens the server processed (the rest came from its cache). Reply tokens re-read: on a turn whose cached prefix stops short of the previous reply's end, the tokens of that reply past the cached prefix, which are read again as prompt. The longest first-token wait is as the client sees it.

| arm | tasks | turns | prompt tokens read (per task) | tokens generated (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) |
|---|---|---|---|---|---|---|
| mbd | 12 | 68 | 39994 (3333) | 25828 (2152) | 0 (0; 0.0 of 255.5) | 19.55 (bugfix-python-affine-cipher, 1) |
| mbd2 | 12 | 62 | 35235 (2936) | 18584 (1549) | 0 (0; 0.0 of 232.0) | 19.46 (bugfix-python-affine-cipher, 1) |
| mbdnew | 12 | 65 | 39762 (3314) | 25659 (2138) | 0 (0; 0.0 of 252.5) | 19.45 (bugfix-python-affine-cipher, 1) |

### The turns that read a reply again

None.
