// Superseded optimization, kept for the post's asides: replaying the decode
// step as a HIP graph. Measured on the final engine (BF16, W7900), switching
// it off changes nothing: tg128 26.47 tok/s with, 26.48 without. The decode
// kernels run long enough that the CPU enqueues launches faster than the GPU
// drains them, so launch overhead never reaches the critical path.
// Not compiled; this is the body of step() from engine/engine.hip. All inputs
// (token, position) already live in device memory so the graph needs no
// per-step arguments.

  if (T == 1 && cfg.graph) {
    if (!s.graph) {  // capture once, replay every step after
      hipGraph_t g;
      CHECK(hipStreamBeginCapture(g_stream, hipStreamCaptureModeGlobal));
      body();
      CHECK(hipStreamEndCapture(g_stream, &g));
      CHECK(hipGraphInstantiate(&s.graph, g, nullptr, nullptr, 0));
    }
    CHECK(hipGraphLaunch(s.graph, g_stream));
  } else {
    body();
  }
