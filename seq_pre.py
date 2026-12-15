
import sys

from collections import Counter

from tokenizer_lab_code.pretokenize import _find_chunk_boundaries, _process_chunk, PATTERN

from tokenizer_lab_code.storage import save_cache



filename, num_chunks, special, output = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

specials = [special]

boundaries = _find_chunk_boundaries(filename, num_chunks, special.encode("utf-8"))

total = Counter()

n = len(boundaries) - 1

for i in range(n):

    a, b = boundaries[i], boundaries[i + 1]

    if a < b:

        total.update(_process_chunk((filename, a, b, specials, PATTERN)))

        print(f"chunk {i+1}/{n} done, unique={len(total)}", flush=True)

save_cache(output, total, special_tokens=specials, source=filename)

print("saved:", output)

