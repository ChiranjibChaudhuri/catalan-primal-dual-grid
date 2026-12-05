"""Fixed-shape inference replay and measured strategy selection."""
import statistics
import time
from tinygrad import Device, TinyJit


class InferenceRunner:
    """Output lifetime: from the second call on, TinyJit replay returns the same output buffer
    every time and the next call overwrites it. Copy a result (for example `.numpy()` or
    `.clone().realize()`) before calling again if you keep it."""

    def __init__(self, layer, strategy):
        if strategy not in layer.strategies:
            raise ValueError("unsupported inference strategy")
        self.layer, self.strategy = layer,strategy
        self.signature = None
        self._parameters = tuple(layer.parameters())
        self._configuration = self._layer_configuration()
        self.tuning = None
        self.candidates = None
        self._jit = TinyJit(self._run)

    def _run(self, x):
        return self.layer(x,strategy=self.strategy).realize()

    def _layer_configuration(self):
        getter = getattr(self.layer,"_inference_configuration",None)
        return None if getter is None else getter()

    def __call__(self, x):
        self.layer._validate(x)
        if self._layer_configuration() != self._configuration:
            raise ValueError("operator settings changed; construct a new inference runner")
        if any(a is not b for a,b in zip(self._parameters,self.layer.parameters())) or len(self._parameters) != len(self.layer.parameters()):
            raise ValueError("parameter objects were replaced; construct a new inference runner")
        signature = (x.shape,x.dtype,x.device)
        if self.signature is None:
            self.signature = signature
        elif self.signature != signature:
            raise ValueError("JIT inference requires the same input shape/dtype/device")
        return self._jit(x)


def measure(runner, example, *, iterations=10, warmup=3):
    """Synchronized host wall timings of already-uploaded fixed-shape execution."""
    if type(iterations) is not int or iterations < 1 or type(warmup) is not int or warmup < 3:
        raise ValueError("iterations must be positive and JIT warmup must be at least three")
    example.realize()
    device = Device[example.device]
    for _ in range(warmup):
        runner(example).realize()
    device.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        runner(example).realize()
        device.synchronize()
        samples.append((time.perf_counter_ns()-start)/1e6)
    return {"median_ms":statistics.median(samples),"minimum_ms":min(samples),"maximum_ms":max(samples),"samples_ms":samples}


def autotune(layer, example, *, iterations=10, warmup=3):
    layer._validate(example)
    runners = {strategy:layer.compiled(strategy) for strategy in layer.strategies}
    records = {strategy:measure(runner,example,iterations=iterations,warmup=warmup) for strategy,runner in runners.items()}
    best = min(records,key=lambda strategy:records[strategy]["median_ms"])
    selected = runners[best]
    selected.candidates = runners  # retain the exact warmed/timed executions
    selected.tuning = {"selected":best,"median_ms":{k:v["median_ms"] for k,v in records.items()},
                       "records":records,"iterations":iterations,"warmup":warmup,
                       "device":layer.device,"input_shape":list(example.shape),"dtype":str(example.dtype)}
    return selected
