#!/usr/bin/env python3
"""C1211: where Inkling 2 Mini's layers and cache slots go in a layer split, worked out without a card.

Usage: python3 -I placement.py [cards ...]   (default: 3 9)

Mirrors llama_model_base::load_tensors on fork branch pascal-p106-v5-loop-slots for inkling2_loop with Inkling 2
Mini's shape (24 layers of weights, layers 6 to 17 run three times: 48 cache slots), every layer on a card, equal
shares (-ts 1,1,...): by index (LLAMA_LOOP_SLOTS=0, upstream), =1 (each layer counts one unit per slot it serves) and
=2 (each layer counts the same). For each it prints the layers of weights and the slots on each card, and the card
changes of one decoded token in a simple model of the scheduler: each slot visit runs its projections and experts on
the card of its weights and its attention on the card of its cache, the token's embedding comes from the host and the
output head sits with the last unit. The attention-residual mixes (each layer reads the outputs of earlier blocks)
add copies but not card changes, and are left out.

Also an est. memory per card for Unsloth's UD-Q4_K_XL at 131,072 tokens with an F16 cache, from the research note's
figures: 16.42 GiB of weights spread evenly over the 24 layers (the output head and the token table not counted
apart), 512 MiB a global-attention slot (layers 5, 11, 17 and 23), 5 MiB a local one; no compute buffers.
"""
import sys

N_PHYS, START, END, PASSES = 24, 6, 18, 3
N_SLOT = N_PHYS + (PASSES - 1) * (END - START)  # 48
GLOBAL = {5, 11, 17, 23}
W_LAYER_GIB = 16.42 / N_PHYS
SLOT_GIB = {True: 0.5, False: 5 / 1024}


def layer_phys(il):
    return il if il < N_PHYS else START + (il - N_PHYS) % (END - START)


def device(pos, cards):
    """upper_bound over the normalized split points, as load_tensors does (every layer offloaded)"""
    frac = pos / (N_SLOT + 1)
    for i in range(cards):
        if (i + 1) / cards > frac:
            return i
    return cards - 1


def placement(cards, mode):
    """the card of each slot's weights and of its cache"""
    if mode == 0:
        cache = [device(il, cards) for il in range(N_SLOT)]
        weights = [cache[layer_phys(il)] for il in range(N_SLOT)]
        return weights, cache
    n_slot = [0] * N_SLOT
    for il in range(N_SLOT):
        n_slot[layer_phys(il)] += 1
    n_weight = sum(1 for n in n_slot if n)
    dev = [None] * N_SLOT
    start = 0.0
    for p in range(N_SLOT):
        if not n_slot[p]:
            continue
        length = float(n_slot[p]) if mode == 1 else N_SLOT / n_weight
        dev[p] = device(start + (length - 1) / 2, cards)
        start += length
    weights = [dev[layer_phys(il)] for il in range(N_SLOT)]
    return weights, weights[:]


def run_order():
    order = list(range(START))
    order += list(range(START, END))
    for k in range(1, PASSES):
        base = N_PHYS + (k - 1) * (END - START)
        order += list(range(base, base + END - START))
    order += list(range(END, N_PHYS))
    return order


def card_changes(cards, weights, cache):
    stations = ['host']
    for s in run_order():
        stations += [weights[s], cache[s], weights[s]]
    stations.append(device(N_SLOT, cards))  # the output head
    gpu = [x for x in stations if x != 'host']
    return sum(1 for a, b in zip(gpu, gpu[1:]) if a != b)


def ranges(xs):
    xs = sorted(xs)
    if not xs:
        return '-'
    out, a, b = [], xs[0], xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
        else:
            out.append(f'{a}-{b}' if a != b else f'{a}')
            a = b = x
    out.append(f'{a}-{b}' if a != b else f'{a}')
    return ','.join(out)


def main():
    cards_list = [int(x) for x in sys.argv[1:]] or [3, 9]
    print('cards\tLLAMA_LOOP_SLOTS\tcard\tlayers_of_weights\tcache_slots\tlayer_runs\test_GiB_UD-Q4_K_XL_131072\tcard_changes_per_token')
    for cards in cards_list:
        for mode in (0, 1, 2):
            weights, cache = placement(cards, mode)
            changes = card_changes(cards, weights, cache)
            out_dev = device(N_SLOT, cards)
            for c in range(cards):
                layers = sorted({layer_phys(il) for il in range(N_SLOT) if weights[il] == c and layer_phys(il) == il})
                slots = [il for il in range(N_SLOT) if cache[il] == c]
                runs = sum(1 for il in range(N_SLOT) if weights[il] == c)
                mem = len(layers) * W_LAYER_GIB + sum(SLOT_GIB[layer_phys(il) in GLOBAL] for il in slots)
                tag = ' +output' if c == out_dev else ''
                print(f'{cards}\t{mode}\t{c}\t{ranges(layers)}\t{len(slots)}\t{runs}\t{mem:.2f}{tag}\t{changes if c == 0 else ""}')


if __name__ == '__main__':
    main()
