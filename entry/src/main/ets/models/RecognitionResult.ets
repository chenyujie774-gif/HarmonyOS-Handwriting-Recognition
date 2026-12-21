// entry/src/main/ets/models/RecognitionResult.ets

export interface RecognitionCandidate {
  text: string;
  confidence: number;
}

/** 单字页面层识别结果。 */
export interface RecognitionResult {
  text: string;
  confidence: number;
  elapsedMs: number;
  candidates: RecognitionCandidate[];
  confidenceGap: number;
  isReliable: boolean;
  enhanced: boolean;
  decision: string;
  message: string;
  manuallyCorrected: boolean;
}

export interface CharacterBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** 多字模式中某一个字符的识别结果。 */
export interface MultiCharacterResult {
  index: number;
  text: string;
  confidence: number;
  candidates: RecognitionCandidate[];
  confidenceGap: number;
  isReliable: boolean;
  enhanced: boolean;
  decision: string;
  message: string;
  manuallyCorrected: boolean;
  box: CharacterBox;
}

/** 多字页面层聚合结果。 */
export interface MultiRecognitionResult {
  text: string;
  elapsedMs: number;
  characters: MultiCharacterResult[];
  charCount: number;
  reliableCount: number;
  uncertainCount: number;
  averageConfidence: number;
  layout: string;
  decision: string;
  message: string;
}
