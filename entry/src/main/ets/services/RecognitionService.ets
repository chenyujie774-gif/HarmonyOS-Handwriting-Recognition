// entry/src/main/ets/services/RecognitionService.ets

import { image } from '@kit.ImageKit';
import { common } from '@kit.AbilityKit';
import { fileIo } from '@kit.CoreFileKit';
import {
  HandwritingRecognizer,
  MultiRecognitionResult as RecognizerMultiRawResult,
  RecognitionResult as RecognizerRawResult
} from '../recognizer/HandwritingRecognizer';
import { MultiTextLayout } from '../recognizer/MultiCharacterSegmenter';
import {
  MultiCharacterResult,
  MultiRecognitionResult,
  RecognitionCandidate,
  RecognitionResult
} from '../models/RecognitionResult';

let recognizer: HandwritingRecognizer | null = null;

export async function initRecognizer(): Promise<void> {
  if (recognizer && recognizer.isReady()) {
    return;
  }
  const context: common.UIAbilityContext = getContext() as common.UIAbilityContext;
  recognizer = new HandwritingRecognizer(context);
  await recognizer.init();
}

export async function recognizeImage(
  uri: string,
  forceInvert: boolean = false
): Promise<RecognitionResult> {
  if (!recognizer || !recognizer.isReady()) {
    throw new Error('识别器未初始化，请先调用 initRecognizer()');
  }

  const startTime: number = Date.now();
  let imageSource: image.ImageSource | null = null;
  let pixelMap: image.PixelMap | null = null;
  let file: fileIo.File | null = null;

  try {
    file = fileIo.openSync(uri, fileIo.OpenMode.READ_ONLY);
    imageSource = image.createImageSource(file.fd);

    const decodingOptions: image.DecodingOptions = {
      desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
    };
    pixelMap = await imageSource.createPixelMap(decodingOptions);

    const rawResult: RecognizerRawResult = await recognizer.recognize(pixelMap, forceInvert);
    const candidates: RecognitionCandidate[] = [];
    for (let i = 0; i < rawResult.top5.length; i++) {
      candidates.push({
        text: rawResult.top5[i].char,
        confidence: rawResult.top5[i].confidence,
      });
    }

    return {
      text: rawResult.char,
      confidence: rawResult.confidence,
      elapsedMs: Date.now() - startTime,
      candidates: candidates,
      confidenceGap: rawResult.confidenceGap,
      isReliable: rawResult.isReliable,
      enhanced: rawResult.enhanced,
      decision: rawResult.decision,
      message: rawResult.message,
      manuallyCorrected: false,
    };
  } finally {
    releaseImageResources(pixelMap, imageSource, file);
  }
}

/**
 * 多字识别服务：整图只解码一次，识别器内部完成分割和逐字推理。
 */
export async function recognizeMultiImage(
  uri: string,
  forceInvert: boolean = false,
  layout: MultiTextLayout = MultiTextLayout.AUTO
): Promise<MultiRecognitionResult> {
  if (!recognizer || !recognizer.isReady()) {
    throw new Error('识别器未初始化，请先调用 initRecognizer()');
  }

  const startTime: number = Date.now();
  let imageSource: image.ImageSource | null = null;
  let pixelMap: image.PixelMap | null = null;
  let file: fileIo.File | null = null;

  try {
    file = fileIo.openSync(uri, fileIo.OpenMode.READ_ONLY);
    imageSource = image.createImageSource(file.fd);

    const decodingOptions: image.DecodingOptions = {
      desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
    };
    pixelMap = await imageSource.createPixelMap(decodingOptions);

    const raw: RecognizerMultiRawResult = await recognizer.recognizeMultiple(
      pixelMap,
      forceInvert,
      layout
    );

    const characters: MultiCharacterResult[] = [];
    for (let i = 0; i < raw.characters.length; i++) {
      const rawItem = raw.characters[i];
      const candidates: RecognitionCandidate[] = [];
      for (let j = 0; j < rawItem.result.top5.length; j++) {
        candidates.push({
          text: rawItem.result.top5[j].char,
          confidence: rawItem.result.top5[j].confidence,
        });
      }

      characters.push({
        index: rawItem.index,
        text: rawItem.result.char,
        confidence: rawItem.result.confidence,
        candidates: candidates,
        confidenceGap: rawItem.result.confidenceGap,
        isReliable: rawItem.result.isReliable,
        enhanced: rawItem.result.enhanced,
        decision: rawItem.result.decision,
        message: rawItem.result.message,
        manuallyCorrected: false,
        box: {
          x: rawItem.region.x,
          y: rawItem.region.y,
          width: rawItem.region.width,
          height: rawItem.region.height,
        },
      });
    }

    return {
      text: raw.text,
      elapsedMs: Date.now() - startTime,
      characters: characters,
      charCount: raw.charCount,
      reliableCount: raw.reliableCount,
      uncertainCount: raw.uncertainCount,
      averageConfidence: raw.averageConfidence,
      layout: raw.layout,
      decision: raw.decision,
      message: raw.message,
    };
  } finally {
    releaseImageResources(pixelMap, imageSource, file);
  }
}

function releaseImageResources(
  pixelMap: image.PixelMap | null,
  imageSource: image.ImageSource | null,
  file: fileIo.File | null
): void {
  try {
    if (pixelMap) pixelMap.release();
  } catch (error) {
    console.error('[RecognitionService] release pixelMap failed: ' + JSON.stringify(error));
  }
  try {
    if (imageSource) imageSource.release();
  } catch (error) {
    console.error('[RecognitionService] release imageSource failed: ' + JSON.stringify(error));
  }
  try {
    if (file) fileIo.closeSync(file);
  } catch (error) {
    console.error('[RecognitionService] close fd failed: ' + JSON.stringify(error));
  }
}

export function releaseRecognizer(): void {
  if (recognizer) {
    recognizer.release();
    recognizer = null;
  }
}
