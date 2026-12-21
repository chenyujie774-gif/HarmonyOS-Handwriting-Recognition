import { describe, it, expect } from '@ohos/hypium';
import { ImagePreprocessor, PreprocessOutput } from '../main/ets/recognizer/ImagePreprocessor';

function makeRgba(width: number, height: number, background: number): Uint8Array {
  const rgba: Uint8Array = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4] = background;
    rgba[i * 4 + 1] = background;
    rgba[i * 4 + 2] = background;
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

function setGray(rgba: Uint8Array, width: number, x: number, y: number, value: number): void {
  const offset: number = (y * width + x) * 4;
  rgba[offset] = value;
  rgba[offset + 1] = value;
  rgba[offset + 2] = value;
  rgba[offset + 3] = 255;
}

function drawSyntheticCharacter(rgba: Uint8Array, width: number, height: number): void {
  // 用三横一竖模拟一块非空笔迹，重点验证预处理流程而非汉字语义。
  for (let x = 8; x < width - 8; x++) {
    setGray(rgba, width, x, 10, 20);
    setGray(rgba, width, x, Math.floor(height / 2), 45);
    setGray(rgba, width, x, height - 11, 30);
  }
  for (let y = 8; y < height - 8; y++) {
    setGray(rgba, width, Math.floor(width / 2), y, 25);
  }
}

export default function preprocessUnitTest() {
  describe('ImagePreprocessor', () => {
    it('trainingAlignedInputHasCorrectShape', 0, () => {
      const width: number = 48;
      const height: number = 48;
      const rgba: Uint8Array = makeRgba(width, height, 255);
      drawSyntheticCharacter(rgba, width, height);

      const output: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
        rgba, width, height, false, 56, false
      );

      expect(output.data.length).assertEqual(4096);
      expect(output.diagnostics.hasContent).assertEqual(true);
      expect(output.diagnostics.cropThreshold).assertEqual(245);
      expect(output.diagnostics.contentSize).assertEqual(56);
      expect(output.diagnostics.adaptiveMask).assertEqual(false);
    });

    it('blankWhiteImageIsRejected', 0, () => {
      const rgba: Uint8Array = makeRgba(40, 40, 255);
      const output: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
        rgba, 40, 40, false, 56, false
      );

      expect(output.data.length).assertEqual(4096);
      expect(output.diagnostics.hasContent).assertEqual(false);
    });

    it('inversePolarityProducesContent', 0, () => {
      const width: number = 48;
      const height: number = 48;
      const rgba: Uint8Array = makeRgba(width, height, 0);
      // 黑底白字，验证四边中位数自动极性判断。
      for (let x = 8; x < width - 8; x++) {
        setGray(rgba, width, x, 12, 240);
        setGray(rgba, width, x, height - 13, 240);
      }
      for (let y = 8; y < height - 8; y++) {
        setGray(rgba, width, 24, y, 240);
      }

      const output: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
        rgba, width, height, false, 56, false
      );
      expect(output.diagnostics.hasContent).assertEqual(true);
      expect(output.diagnostics.borderMedian < 127).assertEqual(true);
    });

    it('adaptiveMaskRejectsUniformGrayBackground', 0, () => {
      // 旧固定阈值 245 会把浅灰纸面全部视为前景；难例通道应该能将其拒识。
      const rgba: Uint8Array = makeRgba(40, 40, 240);
      const output: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
        rgba, 40, 40, false, 56, true
      );

      expect(output.diagnostics.adaptiveMask).assertEqual(true);
      expect(output.diagnostics.hasContent).assertEqual(false);
    });


    it('photoRobustExtractsInkFromGrayGradientBackground', 0, () => {
      const width: number = 96;
      const height: number = 96;
      const rgba: Uint8Array = makeRgba(width, height, 180);

      // 构造灰纸 + 水平亮度渐变 + 轻微纹理，模拟用户截图中的灰色卡纸。
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const gradient: number = 170 + Math.round(60 * x / (width - 1));
          const texture: number = (y % 9) - 4;
          setGray(rgba, width, x, y, Math.max(0, Math.min(255, gradient + texture)));
        }
      }

      // 三横一竖，深色墨迹。
      for (let x = 20; x < 76; x++) {
        for (let dy = 0; dy < 3; dy++) {
          setGray(rgba, width, x, 22 + dy, 25);
          setGray(rgba, width, x, 46 + dy, 35);
          setGray(rgba, width, x, 70 + dy, 30);
        }
      }
      for (let y = 18; y < 78; y++) {
        for (let dx = 0; dx < 3; dx++) {
          setGray(rgba, width, 48 + dx, y, 20);
        }
      }

      const base: PreprocessOutput = ImagePreprocessor.preprocessDetailed(
        rgba, width, height, false, 56, false
      );
      const robust: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
        rgba, width, height, false, 56
      );

      // 固定 245 阈值会把灰纸大面积算进前景；照片鲁棒通道应显著压低背景占比。
      expect(base.diagnostics.foregroundRatio > 0.50).assertEqual(true);
      expect(robust.diagnostics.hasContent).assertEqual(true);
      expect(robust.diagnostics.foregroundRatio < 0.30).assertEqual(true);
      expect(robust.diagnostics.bboxFillRatio < 0.80).assertEqual(true);
      expect(robust.data.length).assertEqual(4096);
    });

    it('photoRobustRejectsUniformGrayCard', 0, () => {
      const rgba: Uint8Array = makeRgba(64, 64, 185);
      const robust: PreprocessOutput = ImagePreprocessor.preprocessPhotoRobust(
        rgba, 64, 64, false, 56
      );
      expect(robust.diagnostics.hasContent).assertEqual(false);
    });
  });
}
