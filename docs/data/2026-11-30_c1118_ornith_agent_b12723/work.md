### The work of each run

Prompt tokens read: the prompt tokens the server processed (the rest came from its cache). Reply tokens re-read: on a turn whose cached prefix stops short of the previous reply's end, the tokens of that reply past the cached prefix, which are read again as prompt. The longest first-token wait is as the client sees it.

| arm | tasks | turns | prompt tokens read (per task) | tokens generated (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) |
|---|---|---|---|---|---|---|
| o5new | 12 | 63 | 35874 (2990) | 22717 (1893) | 0 (0; 0.0 of 354.7) | 26.50 (bugfix-python-affine-cipher, 1) |
| o5ref | 12 | 66 | 37888 (3157) | 33491 (2791) | 0 (0; 0.0 of 377.8) | 26.95 (bugfix-python-affine-cipher, 1) |

### The turns that read a reply again

None.
