//===- Decoder.cpp - Lowering a scheme to the kernel that reads it -*- C++ -*-===//
//
// Part of Meld, under the Apache License v2.0.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Layouts and arithmetic match Simpatico bit for bit: additions wrap.
//
//===----------------------------------------------------------------------===//

#include "meld/Codec/Decoder.h"

#include "meld/Dialect/Codec/IR/CodecDialect.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::meld::codec;

namespace {

/// Channel names of a codec's results, as Simpatico stores them.
SmallVector<StringRef> resultNames(Operation *codec) {
  return TypeSwitch<Operation *, SmallVector<StringRef>>(codec)
      .Case([](BitpackOp) { return SmallVector<StringRef>{"chunk_min", "chunk_bits", "packed"}; })
      .Case([](ForOp) { return SmallVector<StringRef>{"references", "deltas"}; })
      .Case([](ZigzagOp) { return SmallVector<StringRef>{"zigzag"}; })
      .Case([](RawOp) { return SmallVector<StringRef>{"data"}; })
      .Default([](Operation *) { return SmallVector<StringRef>{}; });
}

/// The name of the per-chunk offsets a channel of `type` comes with, if any.
StringRef offsetsName(Type type) {
  if (isa<WordsType>(type))
    return "bp_offsets";
  if (isa<CompactType>(type))
    return "offsets";
  return {};
}

int32_t nodeOf(Operation *codec) {
  return static_cast<int32_t>(codec->getAttrOfType<IntegerAttr>("node").getInt());
}

/// Whether `value` is stored rather than encoded further.
bool isChannel(Value value) { return isa<ChannelsOp>(*value.getUsers().begin()); }

/// A channel within the current chunk.
struct BoundChannel {
  Value pointer;
  /// For words and compact values.
  Value offsets;
  /// The chunk's value of a per-chunk channel, else the chunk's start.
  Value chunkValue;
};

class DecoderBuilder {
public:
  explicit DecoderBuilder(SchemeOp scheme)
      : scheme(scheme), builder(scheme), loc(scheme.getLoc()), element(scheme.getElementType()),
        width(element.getIntOrFloatBitWidth()), chunkSize(scheme.getChunkSize()) {}

  FailureOr<func::FuncOp> build();

private:
  LogicalResult checkDecodable();
  void declareParameters();
  void loadChunk();
  Value decode(Value input, Value position);
  Value readBitpack(BitpackOp bitpack, Value position);

  /// `value`, sign-extended to `type`.
  Value constant(Type type, int64_t value) {
    APInt bits(type.getIntOrFloatBitWidth(), value, /*isSigned=*/true);
    return builder.create<arith::ConstantOp>(loc, builder.getIntegerAttr(type, bits));
  }
  Value i32(int64_t value) { return constant(builder.getI32Type(), value); }
  Value i64(int64_t value) { return constant(builder.getI64Type(), value); }

  Value address(Type type, Value base, Value index) {
    return builder.create<LLVM::GEPOp>(loc, pointerType, type, base, ValueRange{index},
                                       LLVM::GEPNoWrapFlags::inbounds);
  }

  /// An invariant load, which may use the read-only cache.
  Value load(Type type, Value base, Value index) {
    unsigned bytes = type.getIntOrFloatBitWidth() / 8;
    return builder.create<LLVM::LoadOp>(loc, type, address(type, base, index), bytes,
                                        /*isVolatile=*/false, /*isNonTemporal=*/false,
                                        /*isInvariant=*/true);
  }

  SchemeOp scheme;
  OpBuilder builder;
  Location loc;
  Type element;
  unsigned width;
  int64_t chunkSize;
  Type pointerType = LLVM::LLVMPointerType::get(scheme.getContext());

  /// Codecs by node, the order of their channels' parameters.
  SmallVector<Operation *> codecs;
  SmallVector<Type> parameterTypes;
  SmallVector<DictionaryAttr> parameterAttrs;
  /// Stored values in parameter order, with their buffer and offsets
  /// parameters.
  SmallVector<std::pair<Value, std::pair<unsigned, unsigned>>> stored;

  func::FuncOp decoder;
  Value chunk;
  Value chunkStart;
  llvm::DenseMap<Value, BoundChannel> channels;
  /// Per bit-packing, the chunk's field mask.
  llvm::DenseMap<Operation *, Value> fieldMasks;
};

LogicalResult DecoderBuilder::checkDecodable() {
  for (Operation &op : scheme.getBody().front().without_terminator()) {
    if (!isa<BitpackOp, ForOp, ZigzagOp, RawOp>(op))
      return op.emitOpError("has no decoder yet");
    codecs.push_back(&op);
  }
  llvm::stable_sort(codecs, [](Operation *a, Operation *b) { return nodeOf(a) < nodeOf(b); });
  return success();
}

void DecoderBuilder::declareParameters() {
  MLIRContext *context = scheme.getContext();
  auto readOnly = [&](int32_t node, StringRef field) {
    return builder.getDictionaryAttr({
        builder.getNamedAttr(LLVM::LLVMDialect::getNoAliasAttrName(), builder.getUnitAttr()),
        builder.getNamedAttr(LLVM::LLVMDialect::getReadonlyAttrName(), builder.getUnitAttr()),
        builder.getNamedAttr(nodeAttrName, builder.getI32IntegerAttr(node)),
        builder.getNamedAttr(fieldAttrName, builder.getStringAttr(field)),
    });
  };

  for (Operation *codec : codecs) {
    int32_t node = nodeOf(codec);
    for (auto [result, name] : llvm::zip_equal(codec->getResults(), resultNames(codec))) {
      if (!isChannel(result))
        continue;
      unsigned pointer = parameterTypes.size();
      parameterTypes.push_back(pointerType);
      parameterAttrs.push_back(readOnly(node, name));
      unsigned offsets = pointer;
      if (StringRef offsetsField = offsetsName(result.getType()); !offsetsField.empty()) {
        offsets = parameterTypes.size();
        parameterTypes.push_back(pointerType);
        parameterAttrs.push_back(readOnly(node, offsetsField));
      }
      stored.push_back({result, {pointer, offsets}});
    }
  }

  parameterTypes.push_back(pointerType);
  parameterAttrs.push_back(builder.getDictionaryAttr({
      builder.getNamedAttr(LLVM::LLVMDialect::getNoAliasAttrName(), builder.getUnitAttr()),
      builder.getNamedAttr(LLVM::LLVMDialect::getWriteOnlyAttrName(), builder.getUnitAttr()),
      builder.getNamedAttr(outputAttrName, builder.getUnitAttr()),
  }));
  parameterTypes.push_back(builder.getI64Type());
  parameterAttrs.push_back(
      builder.getDictionaryAttr({builder.getNamedAttr(rowsAttrName, builder.getUnitAttr())}));

  auto type = FunctionType::get(context, parameterTypes, {});
  decoder = func::FuncOp::create(loc, (decoderPrefix + scheme.getSymName()).str(), type);
  decoder.setAllArgAttrs(parameterAttrs);
}

void DecoderBuilder::loadChunk() {
  Type i32Type = builder.getI32Type();
  Type fieldType = builder.getIntegerType(std::max(width, 32u));

  for (auto &[value, parameters] : stored) {
    BoundChannel bound;
    bound.pointer = decoder.getArgument(parameters.first);
    Type type = value.getType();
    if (auto perChunk = dyn_cast<PerChunkType>(type)) {
      bound.chunkValue = load(perChunk.getElementType(), bound.pointer, chunk);
    } else if (isa<StridedType>(type)) {
      bound.chunkValue = address(element, bound.pointer, chunkStart);
    } else {
      bound.offsets = decoder.getArgument(parameters.second);
      Value offset = load(i32Type, bound.offsets, chunk);
      Type unit = isa<WordsType>(type) ? i32Type : element;
      bound.chunkValue = address(unit, bound.pointer, offset);
    }
    channels[value] = bound;
  }

  // The low `bits` bits, or none for zero bits. The shift stays below the
  // type's width.
  for (Operation *codec : codecs) {
    auto bitpack = dyn_cast<BitpackOp>(codec);
    if (!bitpack)
      continue;
    Value bits =
        builder.create<arith::ExtUIOp>(loc, fieldType, channels[bitpack.getChunkBits()].chunkValue);
    unsigned fieldWidth = fieldType.getIntOrFloatBitWidth();
    Value shift = builder.create<arith::AndIOp>(
        loc, builder.create<arith::SubIOp>(loc, constant(fieldType, fieldWidth), bits),
        constant(fieldType, fieldWidth - 1));
    Value ones = constant(fieldType, -1);
    Value mask = builder.create<arith::ShRUIOp>(loc, ones, shift);
    Value none =
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, bits, constant(fieldType, 0));
    fieldMasks[bitpack] = builder.create<arith::SelectOp>(loc, none, constant(fieldType, 0), mask);
  }
}

/// The value of `input` at `position` in the chunk.
Value DecoderBuilder::decode(Value input, Value position) {
  Operation *user = *input.getUsers().begin();
  if (isa<ChannelsOp>(user))
    return load(element, channels[input].chunkValue, position);

  return TypeSwitch<Operation *, Value>(user)
      .Case([&](BitpackOp bitpack) { return readBitpack(bitpack, position); })
      .Case([&](ForOp forOp) {
        Value delta = decode(forOp.getDeltas(), position);
        return builder.create<arith::AddIOp>(loc, delta,
                                             channels[forOp.getReferences()].chunkValue);
      })
      .Case([&](ZigzagOp zigzag) {
        // (z >>u 1) ^ -(z & 1)
        Value code = decode(zigzag.getZigzag(), position);
        Value one = constant(element, 1);
        Value half = builder.create<arith::ShRUIOp>(loc, code, one);
        Value sign = builder.create<arith::SubIOp>(loc, constant(element, 0),
                                                   builder.create<arith::AndIOp>(loc, code, one));
        return builder.create<arith::XOrIOp>(loc, half, sign);
      })
      .Case([&](RawOp raw) { return load(element, channels[raw.getData()].chunkValue, position); });
}

/// The chunk's minimum plus the field at `position`. A field of the element's
/// width spans up to 2, 3 or 5 words, all loaded unconditionally: the encoder
/// writes guard words after the last chunk.
Value DecoderBuilder::readBitpack(BitpackOp bitpack, Value position) {
  Type i32Type = builder.getI32Type();
  Value words = channels[bitpack.getPacked()].chunkValue;
  Value bits =
      builder.create<arith::ExtUIOp>(loc, i32Type, channels[bitpack.getChunkBits()].chunkValue);

  Value bit = builder.create<arith::MulIOp>(loc, position, bits);
  Value word = builder.create<arith::ShRUIOp>(loc, bit, i32(5));
  Value shift = builder.create<arith::AndIOp>(loc, bit, i32(31));
  auto wordAt = [&](int64_t offset) {
    Value index = offset == 0 ? word : builder.create<arith::AddIOp>(loc, word, i32(offset));
    return load(i32Type, words, index);
  };

  Value field;
  if (width <= 32) {
    field = builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(0), wordAt(1), shift);
  } else if (width == 64) {
    Type i64Type = builder.getI64Type();
    Value low = builder.create<arith::ExtUIOp>(
        loc, i64Type, builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(0), wordAt(1), shift));
    Value high = builder.create<arith::ExtUIOp>(
        loc, i64Type, builder.create<LLVM::FshrOp>(loc, i32Type, wordAt(1), wordAt(2), shift));
    field =
        builder.create<arith::OrIOp>(loc, low, builder.create<arith::ShLIOp>(loc, high, i64(32)));
  } else {
    Type i128 = builder.getIntegerType(128);
    Value gathered = constant(i128, 0);
    for (int64_t index = 0; index < 4; ++index) {
      Value part = builder.create<arith::ExtUIOp>(loc, i128, wordAt(index));
      if (index != 0)
        part = builder.create<arith::ShLIOp>(loc, part, constant(i128, 32 * index));
      gathered = builder.create<arith::OrIOp>(loc, gathered, part);
    }
    Value wideShift = builder.create<arith::ExtUIOp>(loc, i128, shift);
    gathered = builder.create<arith::ShRUIOp>(loc, gathered, wideShift);
    // The fifth word contributes only to an unaligned field.
    Value topShift = builder.create<arith::AndIOp>(
        loc, builder.create<arith::SubIOp>(loc, constant(i128, 128), wideShift),
        constant(i128, 127));
    Value top = builder.create<arith::ShLIOp>(
        loc, builder.create<arith::ExtUIOp>(loc, i128, wordAt(4)), topShift);
    Value aligned = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, shift, i32(0));
    top = builder.create<arith::SelectOp>(loc, aligned, constant(i128, 0), top);
    field = builder.create<arith::OrIOp>(loc, gathered, top);
  }

  field = builder.create<arith::AndIOp>(loc, field, fieldMasks[bitpack]);
  if (field.getType() != element)
    field = builder.create<arith::TruncIOp>(loc, element, field);
  return builder.create<arith::AddIOp>(loc, channels[bitpack.getChunkMin()].chunkValue, field);
}

FailureOr<func::FuncOp> DecoderBuilder::build() {
  if (failed(checkDecodable()))
    return failure();
  declareParameters();

  Block *entry = decoder.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  Type i32Type = builder.getI32Type();
  Type i64Type = builder.getI64Type();

  // A block per chunk; lanes stride through its rows.
  chunk = builder.create<NVVM::BlockIdXOp>(loc, i32Type);
  Value lane = builder.create<NVVM::ThreadIdXOp>(loc, i32Type);
  chunkStart = builder.create<arith::MulIOp>(
      loc, builder.create<arith::ExtUIOp>(loc, i64Type, chunk), i64(chunkSize));
  Value rows = decoder.getArguments().back();
  Value output = decoder.getArgument(decoder.getNumArguments() - 2);
  Value remaining = builder.create<arith::SubIOp>(loc, rows, chunkStart);
  Value length = builder.create<arith::MinSIOp>(loc, remaining, i64(chunkSize));
  Value any = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, length, i64(0));

  auto inChunk = builder.create<scf::IfOp>(loc, any, /*withElseRegion=*/false);
  builder.setInsertionPoint(inChunk.thenBlock()->getTerminator());
  loadChunk();

  Value end = builder.create<arith::TruncIOp>(loc, i32Type, length);
  auto rowsOfLane = builder.create<scf::ForOp>(loc, lane, end, i32(decoderBlockThreads));
  builder.setInsertionPoint(rowsOfLane.getBody()->getTerminator());
  Value position = rowsOfLane.getInductionVar();
  Value value = decode(scheme.getColumn(), position);
  Value row = builder.create<arith::AddIOp>(loc, chunkStart,
                                            builder.create<arith::ExtUIOp>(loc, i64Type, position));
  builder.create<LLVM::StoreOp>(loc, value, address(element, output, row), width / 8);

  builder.setInsertionPointToEnd(entry);
  builder.create<func::ReturnOp>(loc);

  OpBuilder(scheme).insert(decoder);
  return decoder;
}

/// Replaces every scheme in a module with its decoder.
struct CodecToDecoderPass : PassWrapper<CodecToDecoderPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CodecToDecoderPass)

  StringRef getArgument() const override { return "codec-to-decoder"; }
  StringRef getDescription() const override {
    return "Replace each codec.scheme with the kernel that decodes it";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect, NVVM::NVVMDialect,
                    scf::SCFDialect>();
  }

  void runOnOperation() override {
    for (auto scheme : llvm::make_early_inc_range(getOperation().getOps<SchemeOp>())) {
      if (failed(buildDecoder(scheme)))
        return signalPassFailure();
      scheme.erase();
    }
  }
};

/// Marks each decoder's llvm.func as a kernel with its block size.
struct MarkDecoderKernelsPass : PassWrapper<MarkDecoderKernelsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkDecoderKernelsPass)

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    for (auto funcOp : getOperation().getOps<LLVM::LLVMFuncOp>()) {
      if (!funcOp.getName().starts_with(decoderPrefix))
        continue;
      funcOp->setAttr(NVVM::NVVMDialect::getKernelFuncAttrName(), UnitAttr::get(context));
      funcOp->setAttr(NVVM::NVVMDialect::getReqntidAttrName(),
                      DenseI32ArrayAttr::get(context, {decoderBlockThreads, 1, 1}));
    }
  }
};

} // namespace

FailureOr<func::FuncOp> mlir::meld::codec::buildDecoder(SchemeOp scheme) {
  return DecoderBuilder(scheme).build();
}

std::unique_ptr<Pass> mlir::meld::codec::createCodecToDecoderPass() {
  return std::make_unique<CodecToDecoderPass>();
}

void mlir::meld::codec::buildDecoderLoweringPipeline(OpPassManager &passManager) {
  passManager.addPass(createCanonicalizerPass());
  passManager.addPass(createCSEPass());
  passManager.addPass(createSCFToControlFlowPass());
  passManager.addPass(createArithToLLVMConversionPass());
  passManager.addPass(createConvertControlFlowToLLVMPass());
  passManager.addPass(createConvertFuncToLLVMPass());
  passManager.addPass(createReconcileUnrealizedCastsPass());
  passManager.addPass(std::make_unique<MarkDecoderKernelsPass>());
}

void mlir::meld::codec::registerDecoderDialects(DialectRegistry &registry) {
  registry.insert<CodecDialect, arith::ArithDialect, cf::ControlFlowDialect, func::FuncDialect,
                  LLVM::LLVMDialect, NVVM::NVVMDialect, scf::SCFDialect>();
}
