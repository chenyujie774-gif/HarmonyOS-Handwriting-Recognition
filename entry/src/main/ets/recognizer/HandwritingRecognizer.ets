// entry/src/main/ets/recognizer/HandwritingRecognizer.ets

import { mindSporeLite } from '@kit.MindSporeLiteKit';
import { image } from '@kit.ImageKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { util } from '@kit.ArkTS';
import { common } from '@kit.AbilityKit';
import { fileIo } from '@kit.CoreFileKit';
import { ImagePreprocessor, PreprocessDiagnostics, PreprocessOutput } from './ImagePreprocessor';
import { CharacterRegion, MultiCharacterSegmenter, MultiTextLayout, SegmentationResult } from './MultiCharacterSegmenter';

interface TopKResult {
  index: number;
  value: number;
}

export interface CharCandidate {
  char: string;
  confidence: number;
}

interface PixelData {
  rgba: Uint8Array;
  width: number;
  height: number;
}

/**
 * SDK 原始识别结果。
 * decision:
 *   RELIABLE       - 自动判定结果较可靠
 *   UNCERTAIN      - 结果存在，但建议用户从 Top5 中复核
 *   NO_HANDWRITING - 未检测到有效手写笔画
 */
export interface RecognitionResult {
  char: string;
  confidence: number;
  top5: Array<CharCandidate>;
  confidenceGap: number;
  isReliable: boolean;
  enhanced: boolean;
  decision: string;
  message: string;
}

export interface MultiCharacterRecognitionItem {
  index: number;
  region: CharacterRegion;
  result: RecognitionResult;
}

export interface MultiRecognitionResult {
  text: string;
  characters: MultiCharacterRecognitionItem[];
  charCount: number;
  reliableCount: number;
  uncertainCount: number;
  averageConfidence: number;
  layout: MultiTextLayout;
  decision: string;
  message: string;
}

export enum RecognizerErrorCode {
  SUCCESS = 0,
  MODEL_LOAD_FAILED = 1001,
  MODEL_NOT_INITIALIZED = 1002,
  IMAGE_PREPROCESS_FAILED = 1003,
  INFERENCE_FAILED = 1004,
  INVALID_IMAGE_SIZE = 1005,
  MAPPING_NOT_FOUND = 1006,
}

export class RecognizerError extends Error {
  code: RecognizerErrorCode;

  constructor(code: RecognizerErrorCode, message: string) {
    super(message);
    this.code = code;
    this.name = 'RecognizerError';
  }
}

/**
 * 手写汉字识别器。
 *
 * 改进点：
 * 1. 端侧预处理严格对齐训练端，而不是把灰度图硬二值化；
 * 2. 自动检测训练白纸分布与真实照片背景是否失配；灰纸/阴影场景进入局部背景归一化通道；
 * 3. 对普通低置信度样本使用轻量多尺度，只有仍不稳定时才追加照片鲁棒兜底；
 * 4. 使用多视图 logits 融合，并根据 Top1 概率和 Top1-Top2 差值进行可靠性判断；
 * 5. 背景严重失配时禁止把污染的 base logits 与鲁棒结果融合，避免“错误信息平均化”。
 */
export class HandwritingRecognizer {
  private model: mindSporeLite.Model | null = null;
  private isInitialized: boolean = false;
  private charMapping: string[] = [];
  private context: Context;

  private static readonly INPUT_SIZE: number = 64;
  private static readonly OUTPUT_SIZE: number = 3755;

  // “是否触发难例重试”的阈值。阈值较宽松，目的是把不确定样本交给第二阶段处理。
  private static readonly ENHANCE_CONFIDENCE_THRESHOLD: number = 0.70;
  private static readonly ENHANCE_GAP_THRESHOLD: number = 0.18;
  // 最终可靠性阈值。低于该阈值仍返回 Top5，但 UI 会明确提示复核。
  private static readonly RELIABLE_CONFIDENCE_THRESHOLD: number = 0.55;
  private static readonly RELIABLE_GAP_THRESHOLD: number = 0.08;

  constructor(context: Context) {
    this.context = context;
  }

  async init(): Promise<void> {
    try {
      const modelPath: string = await this.copyModelToCache('model.ms');

      const msContext: mindSporeLite.Context = {};
      msContext.target = ['cpu'];
      msContext.cpu = {};
      msContext.cpu.threadNum = 2;
      msContext.cpu.threadAffinityMode = 1;
      msContext.cpu.precisionMode = 'enforce_fp32';

      this.model = await mindSporeLite.loadModelFromFile(modelPath, msContext);
      await this.loadCharacterMapping();

      if (this.charMapping.length !== HandwritingRecognizer.OUTPUT_SIZE) {
        throw new RecognizerError(
          RecognizerErrorCode.MAPPING_NOT_FOUND,
          '字符映射数量 ' + this.charMapping.length + ' != 模型类别数 ' + HandwritingRecognizer.OUTPUT_SIZE
        );
      }

      this.isInitialized = true;
      console.info('[HandwritingRecognizer] 初始化成功, classes=' + this.charMapping.length);
    } catch (error) {
      this.isInitialized = false;
      this.model = null;
      if (error instanceof RecognizerError) {
        throw error;
      }
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.MODEL_LOAD_FAILED,
        '模型加载失败: ' + err.message
      );
    }
  }

  private async copyModelToCache(fileName: string): Promise<string> {
    try {
      const rawFile: Uint8Array = await this.context.resourceManager.getRawFileContent(fileName);
      const cacheDir: string = (this.context as common.UIAbilityContext).cacheDir;
      const modelPath: string = cacheDir + '/' + fileName;

      const modelBuffer: ArrayBuffer = new ArrayBuffer(rawFile.byteLength);
      new Uint8Array(modelBuffer).set(rawFile);
      const file: fileIo.File = await fileIo.open(
        modelPath,
        fileIo.OpenMode.CREATE | fileIo.OpenMode.WRITE_ONLY
      );
      try {
        await fileIo.write(file.fd, modelBuffer);
      } finally {
        await fileIo.close(file.fd);
      }
      return modelPath;
    } catch (error) {
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.MODEL_LOAD_FAILED,
        '模型复制失败: ' + err.message
      );
    }
  }

  private async loadCharacterMapping(): Promise<void> {
    try {
      const rawFile: Uint8Array = await this.context.resourceManager.getRawFileContent('char_map.json');
      const text: string = new util.TextDecoder('utf-8').decode(new Uint8Array(rawFile));
      this.charMapping = JSON.parse(text) as string[];
    } catch (error) {
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.MAPPING_NOT_FOUND,
        '字符映射表加载失败: ' + err.message
      );
    }
  }

  /**
   * 识别单个手写汉字。
   * 默认先跑训练一致预处理；只有难例才追加两次增强推理。
   */
  async recognize(
    imagePixelMap: image.PixelMap,
    forceInvert: boolean = false
  ): Promise<RecognitionResult> {
    this.ensureReady();
    try {
      const pixels: PixelData = await this.readPixelMap(imagePixelMap);
      return await this.recognizePixelData(pixels, forceInvert);
    } catch (error) {
      if (error instanceof RecognizerError) {
        throw error;
      }
      const err: BusinessError = error as BusinessError;
      console.error('[HandwritingRecognizer] 推理失败: ' + err.message);
      throw new RecognizerError(
        RecognizerErrorCode.INFERENCE_FAILED,
        '推理失败: ' + err.message
      );
    }
  }

  /**
   * 多字连续识别：分割 -> 单字识别 -> 阅读顺序重组。
   * 复用同一套模型，不改变 3755 类分类头。
   */
  async recognizeMultiple(
    imagePixelMap: image.PixelMap,
    forceInvert: boolean = false,
    preferredLayout: MultiTextLayout = MultiTextLayout.AUTO
  ): Promise<MultiRecognitionResult> {
    this.ensureReady();

    try {
      const pixels: PixelData = await this.readPixelMap(imagePixelMap);
      const segmentation: SegmentationResult = MultiCharacterSegmenter.segment(
        pixels.rgba,
        pixels.width,
        pixels.height,
        preferredLayout,
        forceInvert
      );

      if (segmentation.regions.length === 0) {
        return {
          text: '',
          characters: [],
          charCount: 0,
          reliableCount: 0,
          uncertainCount: 0,
          averageConfidence: 0,
          layout: segmentation.layout,
          decision: 'NO_HANDWRITING',
          message: segmentation.message,
        };
      }

      const items: MultiCharacterRecognitionItem[] = [];
      let text: string = '';
      let confidenceSum: number = 0;
      let reliableCount: number = 0;
      let uncertainCount: number = 0;

      // MindSpore Lite 当前模型实例按顺序执行，避免同一 tensor 被并发 predict 复用。
      for (let i = 0; i < segmentation.regions.length; i++) {
        const region: CharacterRegion = segmentation.regions[i];
        const cropped: PixelData = this.cropPixelData(pixels, region);
        const result: RecognitionResult = await this.recognizePixelData(cropped, forceInvert);

        items.push({
          index: i,
          region: region,
          result: result,
        });

        if (result.decision === 'NO_HANDWRITING' || result.char.length === 0) {
          text += '□';
          uncertainCount++;
        } else {
          text += result.char;
          confidenceSum += result.confidence;
          if (result.isReliable) {
            reliableCount++;
          } else {
            uncertainCount++;
          }
        }
      }

      const validCount: number = Math.max(1, items.length);
      const averageConfidence: number = confidenceSum / validCount;
      const allReliable: boolean = reliableCount === items.length && items.length > 0;
      const decision: string = allReliable ? 'RELIABLE' : 'UNCERTAIN';
      const layoutText: string = segmentation.layout === MultiTextLayout.HORIZONTAL ? '横排' : '竖排';
      const message: string = allReliable
        ? '已完成' + layoutText + '多字分割与逐字识别，全部字符结果较稳定'
        : '已识别 ' + items.length + ' 个字符，其中 ' + uncertainCount + ' 个建议从 Top5 中复核';

      console.info(
        '[HandwritingRecognizer] multi result=' + text +
        ', chars=' + items.length +
        ', reliable=' + reliableCount +
        ', layout=' + segmentation.layout
      );

      return {
        text: text,
        characters: items,
        charCount: items.length,
        reliableCount: reliableCount,
        uncertainCount: uncertainCount,
        averageConfidence: averageConfidence,
        layout: segmentation.layout,
        decision: decision,
        message: message,
      };
    } catch (error) {
      if (error instanceof RecognizerError) {
        throw error;
      }
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.IMAGE_PREPROCESS_FAILED,
        '多字分割或识别失败: ' + err.message
      );
    }
  }

  /**
   * 在已经读取到 RGBA 的情况下执行单字识别。
   * 多字模式切出单字框后直接复用该方法，保证单字/多字完全共享同一识别链路。
   */
  private async recognizePixelData(
    pixels: PixelData,
    forceInvert: boolean = false
  ): Promise<RecognitionResult> {
    // 第一阶段：尽量保持训练端一致。该阶段对接近白纸的输入效果最好。
    const basePreprocess: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
      pixels.rgba,
      pixels.width,
      pixels.height,
      forceInvert,
      56,
      false
    );

    if (!basePreprocess.diagnostics.hasContent) {
      // 固定阈值找不到内容时仍尝试照片鲁棒通道，避免深灰纸/阴影造成漏检。
      const fallbackPhoto: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
        pixels.rgba,
        pixels.width,
        pixels.height,
        forceInvert,
        56
      );
      if (!fallbackPhoto.diagnostics.hasContent) {
        return this.noHandwritingResult('未检测到有效手写笔画');
      }
      const fallbackLogits: Float32Array = await this.runInference(fallbackPhoto.data);
      const fallbackResult: RecognitionResult = this.postprocessLogits(fallbackLogits, true);
      fallbackResult.message = fallbackResult.isReliable
        ? '已启用背景归一化，消除纸张颜色和光照后得到稳定结果'
        : '已消除纸张颜色和光照，但模型仍不确定，建议从 Top5 中复核';
      return fallbackResult;
    }

    const baseLogits: Float32Array = await this.runInference(basePreprocess.data);
    const baseResult: RecognitionResult = this.postprocessLogits(baseLogits, false);

    // 关键判断：训练固定阈值把过多像素当成前景，说明真实照片背景与 GNT 白纸分布失配。
    // 例如灰色卡纸在 threshold=245 下会让整张纸面都成为“前景”。
    const backgroundMismatch: boolean = this.isBackgroundMismatch(
      basePreprocess.diagnostics
    );

    if (backgroundMismatch) {
      return await this.recognizeWithPhotoNormalization(
        pixels,
        forceInvert,
        baseResult
      );
    }

    const shouldEnhance: boolean = this.shouldRunEnhancedInference(
      baseResult,
      basePreprocess.diagnostics
    );
    if (!shouldEnhance) {
      return baseResult;
    }

    // 普通白纸难例：先跑一个训练邻近尺度，避免无条件三次推理造成延迟。
    const adaptivePreprocess: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
      pixels.rgba,
      pixels.width,
      pixels.height,
      forceInvert,
      58,
      true
    );
    let bestResult: RecognitionResult = baseResult;
    let bestScore: number = this.resultScore(baseResult);

    if (adaptivePreprocess.diagnostics.hasContent) {
      const adaptiveLogits: Float32Array = await this.runInference(adaptivePreprocess.data);
      const fused: Float32Array = this.fuseLogits([baseLogits, adaptiveLogits]);
      const adaptiveResult: RecognitionResult = this.postprocessLogits(fused, true);
      const adaptiveScore: number = this.resultScore(adaptiveResult);
      if (adaptiveScore > bestScore - 0.02) {
        bestResult = adaptiveResult;
        bestScore = adaptiveScore;
      }
    }

    // 如果仍然不确定，再启用背景归一化作为“域偏移兜底”，但不强行覆盖更好的原结果。
    if (!bestResult.isReliable) {
      const photoPreprocess: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
        pixels.rgba,
        pixels.width,
        pixels.height,
        forceInvert,
        56
      );
      if (photoPreprocess.diagnostics.hasContent) {
        const photoLogits: Float32Array = await this.runInference(photoPreprocess.data);
        const photoResult: RecognitionResult = this.postprocessLogits(photoLogits, true);
        const photoScore: number = this.resultScore(photoResult);
        if (photoScore > bestScore + 0.02) {
          photoResult.message = photoResult.isReliable
            ? '低置信度样本经背景归一化后获得稳定结果'
            : '已尝试背景归一化，结果仍建议从 Top5 中复核';
          bestResult = photoResult;
        }
      }
    }

    return bestResult;
  }

  /**
   * 灰纸/阴影/桌面背景专用通道。
   * 这里故意不与 base logits 融合：当 base 已把整张背景当作前景时，base logits 本身就是污染信息。
   */
  private async recognizeWithPhotoNormalization(
    pixels: PixelData,
    forceInvert: boolean,
    baseResult: RecognitionResult
  ): Promise<RecognitionResult> {
    const first: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
      pixels.rgba,
      pixels.width,
      pixels.height,
      forceInvert,
      56
    );
    if (!first.diagnostics.hasContent) {
      return this.noHandwritingResult('检测到复杂背景，但背景归一化后未发现稳定汉字笔迹');
    }

    const firstLogits: Float32Array = await this.runInference(first.data);
    let photoResult: RecognitionResult = this.postprocessLogits(firstLogits, true);
    let photoScore: number = this.resultScore(photoResult);

    // 只有背景归一化后的结果仍不稳定时才追加一个轻微尺度，减少正常图片耗时。
    if (!photoResult.isReliable) {
      const second: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
        pixels.rgba,
        pixels.width,
        pixels.height,
        forceInvert,
        58
      );
      if (second.diagnostics.hasContent) {
        const secondLogits: Float32Array = await this.runInference(second.data);
        const fused: Float32Array = this.fuseLogits([firstLogits, secondLogits]);
        const fusedResult: RecognitionResult = this.postprocessLogits(fused, true);
        const fusedScore: number = this.resultScore(fusedResult);
        if (fusedScore >= photoScore - 0.01) {
          photoResult = fusedResult;
          photoScore = fusedScore;
        }
      }
    }

    const baseScore: number = this.resultScore(baseResult);
    // 背景失配时默认信任 photoResult；只有其明显更差且 base 本身并非极低置信度才保留 base。
    if (
      baseResult.confidence >= 0.20 &&
      baseScore > photoScore + 0.18
    ) {
      baseResult.enhanced = true;
      baseResult.message = '检测到复杂背景；背景归一化未改善结果，保留原始候选并建议复核';
      return baseResult;
    }

    photoResult.message = photoResult.isReliable
      ? '已启用灰底/阴影背景归一化，先消除纸张颜色与光照再识别'
      : '已启用灰底/阴影背景归一化；结果仍不稳定，请优先检查 Top5 或重新拍摄';
    return photoResult;
  }

  private isBackgroundMismatch(diagnostics: PreprocessDiagnostics): boolean {
    return (
      diagnostics.foregroundRatio > 0.35 ||
      diagnostics.bboxFillRatio > 0.88
    );
  }

  private resultScore(result: RecognitionResult): number {
    return result.confidence + result.confidenceGap;
  }

  private ensureReady(): void {
    if (!this.isInitialized || !this.model) {
      throw new RecognizerError(
        RecognizerErrorCode.MODEL_NOT_INITIALIZED,
        '请先调用 init() 初始化识别器'
      );
    }
  }

  /** 从整图复制一个字符区域，避免创建额外 PixelMap。 */
  private cropPixelData(source: PixelData, region: CharacterRegion): PixelData {
    const x0: number = Math.max(0, Math.min(source.width - 1, region.x));
    const y0: number = Math.max(0, Math.min(source.height - 1, region.y));
    const x1: number = Math.max(x0 + 1, Math.min(source.width, region.x + region.width));
    const y1: number = Math.max(y0 + 1, Math.min(source.height, region.y + region.height));
    const cropW: number = x1 - x0;
    const cropH: number = y1 - y0;
    const rgba: Uint8Array = new Uint8Array(cropW * cropH * 4);

    for (let y = 0; y < cropH; y++) {
      const sourceRow: number = ((y0 + y) * source.width + x0) * 4;
      const targetRow: number = y * cropW * 4;
      for (let x = 0; x < cropW * 4; x++) {
        rgba[targetRow + x] = source.rgba[sourceRow + x];
      }
    }

    return {
      rgba: rgba,
      width: cropW,
      height: cropH,
    };
  }

  /**
   * PixelMap 读取失败属于预处理错误，不应被包成 1004。
   */
  private async readPixelMap(pixelMap: image.PixelMap): Promise<PixelData> {
    try {
      if (!pixelMap) {
        throw new Error('PixelMap is null');
      }
      const imageInfo: image.ImageInfo = await pixelMap.getImageInfo();
      const width: number = imageInfo.size.width;
      const height: number = imageInfo.size.height;
      if (width <= 0 || height <= 0) {
        throw new RecognizerError(
          RecognizerErrorCode.INVALID_IMAGE_SIZE,
          '图片尺寸无效: ' + width + 'x' + height
        );
      }

      const pixelBuffer: ArrayBuffer = new ArrayBuffer(width * height * 4);
      await pixelMap.readPixelsToBuffer(pixelBuffer);
      return {
        rgba: new Uint8Array(pixelBuffer),
        width: width,
        height: height,
      };
    } catch (error) {
      if (error instanceof RecognizerError) {
        throw error;
      }
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.IMAGE_PREPROCESS_FAILED,
        '图片预处理失败: ' + err.message
      );
    }
  }

  private async runInference(input: Float32Array): Promise<Float32Array> {
    const model: mindSporeLite.Model | null = this.model;
    if (!model) {
      throw new RecognizerError(
        RecognizerErrorCode.MODEL_NOT_INITIALIZED,
        '模型未初始化'
      );
    }

    const expectedLength: number = HandwritingRecognizer.INPUT_SIZE * HandwritingRecognizer.INPUT_SIZE;
    if (input.length !== expectedLength) {
      throw new RecognizerError(
        RecognizerErrorCode.IMAGE_PREPROCESS_FAILED,
        '模型输入长度错误: ' + input.length + ' != ' + expectedLength
      );
    }

    try {
      const inputs: mindSporeLite.MSTensor[] = model.getInputs();
      if (!inputs || inputs.length === 0) {
        throw new Error('模型输入 Tensor 不存在');
      }
      inputs[0].setData(input.buffer);
      const outputs: mindSporeLite.MSTensor[] = await model.predict(inputs);
      if (!outputs || outputs.length === 0) {
        throw new Error('模型没有输出');
      }

      const rawData: ArrayBuffer = outputs[0].getData();
      const rawLogits: Float32Array = new Float32Array(rawData);
      if (rawLogits.length !== HandwritingRecognizer.OUTPUT_SIZE) {
        throw new Error(
          '模型输出类别数错误: ' + rawLogits.length + ' != ' + HandwritingRecognizer.OUTPUT_SIZE
        );
      }

      // 主动复制，避免底层 Tensor 下一次 predict 后复用缓冲区影响多视图融合。
      const logits: Float32Array = new Float32Array(rawLogits.length);
      logits.set(rawLogits);
      return logits;
    } catch (error) {
      const err: BusinessError = error as BusinessError;
      throw new RecognizerError(
        RecognizerErrorCode.INFERENCE_FAILED,
        '推理执行失败: ' + err.message
      );
    }
  }

  private shouldRunEnhancedInference(
    result: RecognitionResult,
    diagnostics: PreprocessDiagnostics
  ): boolean {
    return (
      result.confidence < HandwritingRecognizer.ENHANCE_CONFIDENCE_THRESHOLD ||
      result.confidenceGap < HandwritingRecognizer.ENHANCE_GAP_THRESHOLD ||
      diagnostics.foregroundRatio > 0.55 ||
      diagnostics.bboxFillRatio > 0.90
    );
  }

  /**
   * 多视图 logits 融合。
   * 首次训练一致视图权重 0.5，其余增强视图均分剩余 0.5。
   */
  private fuseLogits(logitViews: Float32Array[]): Float32Array {
    if (logitViews.length === 1) {
      const single: Float32Array = new Float32Array(logitViews[0].length);
      single.set(logitViews[0]);
      return single;
    }

    const fused: Float32Array = new Float32Array(logitViews[0].length);
    const baseWeight: number = 0.5;
    const retryWeight: number = 0.5 / (logitViews.length - 1);

    for (let i = 0; i < fused.length; i++) {
      let value: number = logitViews[0][i] * baseWeight;
      for (let view = 1; view < logitViews.length; view++) {
        value += logitViews[view][i] * retryWeight;
      }
      fused[i] = value;
    }
    return fused;
  }

  /** 后处理：softmax + Top5 + 可靠性判定。 */
  private postprocessLogits(logits: Float32Array, enhanced: boolean): RecognitionResult {
    if (this.charMapping.length !== HandwritingRecognizer.OUTPUT_SIZE) {
      throw new RecognizerError(
        RecognizerErrorCode.MAPPING_NOT_FOUND,
        '字符映射表未正确加载'
      );
    }

    const probabilities: Float32Array = this.softmax(logits);
    const top5Indices: TopKResult[] = this.getTopK(probabilities, 5);
    if (top5Indices.length === 0) {
      throw new RecognizerError(
        RecognizerErrorCode.INFERENCE_FAILED,
        '无法获得候选结果'
      );
    }

    const top1: TopKResult = top5Indices[0];
    const top2Confidence: number = top5Indices.length > 1 ? top5Indices[1].value : 0;
    const confidenceGap: number = top1.value - top2Confidence;

    if (top1.index < 0 || top1.index >= this.charMapping.length) {
      throw new RecognizerError(
        RecognizerErrorCode.MAPPING_NOT_FOUND,
        '索引 ' + top1.index + ' 超出映射表范围'
      );
    }

    const candidates: Array<CharCandidate> = [];
    for (let i = 0; i < top5Indices.length; i++) {
      const item: TopKResult = top5Indices[i];
      candidates.push({
        char: this.charMapping[item.index],
        confidence: item.value,
      });
    }

    const reliable: boolean =
      top1.value >= HandwritingRecognizer.RELIABLE_CONFIDENCE_THRESHOLD &&
      confidenceGap >= HandwritingRecognizer.RELIABLE_GAP_THRESHOLD;

    const result: RecognitionResult = {
      char: this.charMapping[top1.index],
      confidence: top1.value,
      top5: candidates,
      confidenceGap: confidenceGap,
      isReliable: reliable,
      enhanced: enhanced,
      decision: reliable ? 'RELIABLE' : 'UNCERTAIN',
      message: reliable
        ? (enhanced ? '已通过自适应增强识别得到稳定结果' : '识别结果较稳定')
        : '候选字差异较小，建议从 Top5 中复核或重新拍摄',
    };

    console.info(
      '[HandwritingRecognizer] result=' + result.char +
      ', confidence=' + result.confidence.toFixed(4) +
      ', gap=' + result.confidenceGap.toFixed(4) +
      ', enhanced=' + result.enhanced +
      ', decision=' + result.decision
    );
    return result;
  }

  private noHandwritingResult(message: string): RecognitionResult {
    return {
      char: '',
      confidence: 0,
      top5: [],
      confidenceGap: 0,
      isReliable: false,
      enhanced: false,
      decision: 'NO_HANDWRITING',
      message: message,
    };
  }

  private softmax(logits: Float32Array): Float32Array {
    let maxLogit: number = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }

    const probabilities: Float32Array = new Float32Array(logits.length);
    let sumExp: number = 0;
    for (let i = 0; i < logits.length; i++) {
      const value: number = Math.exp(logits[i] - maxLogit);
      probabilities[i] = value;
      sumExp += value;
    }

    if (sumExp <= 0 || sumExp === Infinity || sumExp !== sumExp) {
      throw new RecognizerError(
        RecognizerErrorCode.INFERENCE_FAILED,
        'Softmax 计算异常'
      );
    }

    for (let i = 0; i < probabilities.length; i++) {
      probabilities[i] = probabilities[i] / sumExp;
    }
    return probabilities;
  }

  private getTopK(values: Float32Array, k: number): Array<TopKResult> {
    const top: Array<TopKResult> = [];
    for (let i = 0; i < values.length; i++) {
      const candidate: TopKResult = { index: i, value: values[i] };
      let inserted: boolean = false;
      for (let j = 0; j < top.length; j++) {
        if (candidate.value > top[j].value) {
          top.splice(j, 0, candidate);
          inserted = true;
          break;
        }
      }
      if (!inserted && top.length < k) {
        top.push(candidate);
      }
      if (top.length > k) {
        top.pop();
      }
    }
    return top;
  }

  release(): void {
    this.model = null;
    this.isInitialized = false;
    this.charMapping = [];
    console.info('[HandwritingRecognizer] 资源已释放');
  }

  isReady(): boolean {
    return this.isInitialized && this.model !== null && this.charMapping.length === HandwritingRecognizer.OUTPUT_SIZE;
  }
}
