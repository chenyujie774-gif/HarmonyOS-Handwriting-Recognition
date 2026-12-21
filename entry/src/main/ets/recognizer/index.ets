// entry/src/main/ets/recognizer/index.ets

export { IHandwritingRecognizer, RecognitionResult as LegacyRecognitionResult } from './IHandwritingRecognizer';
export {
  HandwritingRecognizer,
  RecognitionResult,
  MultiRecognitionResult,
  MultiCharacterRecognitionItem,
  CharCandidate,
  RecognizerError,
  RecognizerErrorCode,
} from './HandwritingRecognizer';
export { RecognitionError, RecognitionErrorCode } from './error_types';

export { MultiCharacterSegmenter, MultiTextLayout, CharacterRegion, SegmentationResult } from './MultiCharacterSegmenter';
