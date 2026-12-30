"""Import as alternate via SEQUENCE=probe in a separate untimed Trainer run."""
from areno.accel.kernels import cce

original = cce.replay_normalizer
selected = "probe"
index = 0


class Probe:
    def __getitem__(self, grid):
        def observe(*args, **kwargs):
            global index
            index += 1
            mask = args[3] < 0.125
            print("TRIGGER", mask.numel(), mask.sum().item(), grid[0],
                  sum(int(t.any().item()) for t in mask.split(32)), flush=True)
            return original[grid](*args, **kwargs)
        return observe


cce.replay_normalizer = Probe()
