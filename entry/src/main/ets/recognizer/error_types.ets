// entry/src/main/ets/recognizer/error_types.ets
// 与 HandwritingRecognizer.ets 中 SDK 错误码保持一致，避免 Mock/真实实现出现两套编号。

export enum RecognitionErrorCode {
  SUCCESS = 0,
  MODEL_LOAD_FAILED = 1001,
  MODEL_NOT_INITIALIZED = 1002,
  IMAGE_PREPROCESS_FAILED = 1003,
  INFERENCE_FAILED = 1004,
  INVALID_IMAGE_SIZE = 1005,
  MAPPING_NOT_FOUND = 1006,
}

export class RecognitionError extends Error {
  code: RecognitionErrorCode;

  constructor(code: RecognitionErrorCode, message: string) {
    super(message);
    this.code = code;
    this.name = 'RecognitionError';
  }

  getUserFriendlyMessage(): string {
    switch (this.code) {
      case RecognitionErrorCode.MODEL_LOAD_FAILED:
        return '模型加载失败，请重启应用';
      case RecognitionErrorCode.MODEL_NOT_INITIALIZED:
        return '系统初始化中，请稍后再试';
      case RecognitionErrorCode.IMAGE_PREPROCESS_FAILED:
        return '图片无效或预处理失败，请重新拍摄';
      case RecognitionErrorCode.INFERENCE_FAILED:
        return '识别失败，请重试';
      case RecognitionErrorCode.INVALID_IMAGE_SIZE:
        return '图片尺寸无效，请重新选择图片';
      case RecognitionErrorCode.MAPPING_NOT_FOUND:
        return '字符映射文件异常，请重新安装应用';
      default:
        return '未知错误，请重试';
    }
  }
}
