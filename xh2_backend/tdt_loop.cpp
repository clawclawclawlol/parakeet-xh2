// Appended to the generated HDPL block helpers by build_loop.py.
HDPL_KEYWORD_DEVICE void sdk_entry(Context &ctx) {
  constexpr int blank = 8192, frames = 68, limit = 10;
  static_assert(2 + frames * limit <= traceWords);
  auto outer = ctx.variableMemSpaces;
  const auto scratch = outer[1] + scratchOffset;
  const auto embeddings = ctx.constantMemSpaces[embeddingSlot];
  auto state = ctx.constantMemSpaces[initialSlot];
  auto output = reinterpret_cast<int32_t *>(outer[3]);
  bool leader = ctx.coreId == 0 && ctx.tileId == 0 && ctx.hartLogicId == 0;
  // Redirect all step results into private GM. Only the decision trace leaves XH2.
  uint64_t ports[] = {outer[0], outer[1], outer[2], scratch, scratch + 16384, scratch + 20480};
  ctx.variableMemSpaces = ports;
  FlowFrame call{ctx, {}, {true, true, true}};
  int count = 0, frame = 0, symbols = 0, last = blank;
  bool predict = true;
  while (frame < frames && count < frames * limit) {
    call.values[0] = outer[0] + frame * 1280;
    // A blank leaves the predictor inputs unchanged. Reuse its candidate
    // state and projection, even for consecutive blanks and zero skips.
    if (predict) {
      call.values[1] = embeddings + last * 1280;
      call.values[2] = state;
      sdk_invoke_0(reinterpret_cast<int64_t>(&call), 0, 0);
    }
    sdk_invoke_1(reinterpret_cast<int64_t>(&call), 0, 0);
    // The block helper drains NPU commands before returning. All harts must
    // finish reading the decision before the next step reuses its buffer.
    device::invalidateDCache(ctx, ports[4], 8);
    device::barrierForTilesInAllCores(ctx);
    auto ids = reinterpret_cast<const volatile uint32_t *>(ports[4]);
    unsigned token = ids[0], duration = ids[1];
    device::barrierForTilesInAllCores(ctx);
    if (token > blank || duration > 4) {
      count = 0;
      break;
    }
    if (leader) output[2 + count] = token | (duration << 16);
    ++count;
    predict = token != blank;
    if (predict) {
      last = token;
      state = ports[3];
      ports[3] = state == scratch ? scratch + 8192 : scratch;
    }
    int advance = duration + (++symbols == limit);
    if (advance) symbols = 0;
    frame += advance;
    device::barrierForTilesInAllCores(ctx);
  }
  ctx.variableMemSpaces = outer;
  if (leader) {
    output[0] = count;
    output[1] = frame;
    for (int i = 2 + count; i < traceWords; ++i) output[i] = 0;
    device::flushDCache(outer[3], 4 * traceWords);
  }
  device::barrierForTilesInAllCores(ctx);
}
