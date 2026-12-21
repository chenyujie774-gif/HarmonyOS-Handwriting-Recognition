import { describe, it, expect } from '@ohos/hypium';
import {
  MultiCharacterSegmenter,
  MultiTextLayout,
  SegmentationResult
} from '../main/ets/recognizer/MultiCharacterSegmenter';

function makeRgba(width: number, height: number, background: number = 255): Uint8Array {
  const rgba: Uint8Array = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4] = background;
    rgba[i * 4 + 1] = background;
    rgba[i * 4 + 2] = background;
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

function fillRect(
  rgba: Uint8Array,
  width: number,
  x0: number,
  y0: number,
  w: number,
  h: number,
  value: number = 20
): void {
  for (let y = y0; y < y0 + h; y++) {
    for (let x = x0; x < x0 + w; x++) {
      const offset: number = (y * width + x) * 4;
      rgba[offset] = value;
      rgba[offset + 1] = value;
      rgba[offset + 2] = value;
      rgba[offset + 3] = 255;
    }
  }
}

export default function multiCharacterSegmenterTest() {
  describe('MultiCharacterSegmenter', () => {
    it('segmentsThreeHorizontalCharacters', 0, () => {
      const width: number = 140;
      const height: number = 60;
      const rgba: Uint8Array = makeRgba(width, height);
      fillRect(rgba, width, 12, 14, 26, 30);
      fillRect(rgba, width, 55, 14, 26, 30);
      fillRect(rgba, width, 98, 14, 26, 30);

      const result: SegmentationResult = MultiCharacterSegmenter.segment(
        rgba, width, height, MultiTextLayout.HORIZONTAL, false
      );
      expect(result.regions.length).assertEqual(3);
      expect(result.layout).assertEqual(MultiTextLayout.HORIZONTAL);
      expect(result.regions[0].x < result.regions[1].x).assertEqual(true);
      expect(result.regions[1].x < result.regions[2].x).assertEqual(true);
    });

    it('segmentsThreeVerticalCharacters', 0, () => {
      const width: number = 60;
      const height: number = 140;
      const rgba: Uint8Array = makeRgba(width, height);
      fillRect(rgba, width, 14, 12, 30, 26);
      fillRect(rgba, width, 14, 55, 30, 26);
      fillRect(rgba, width, 14, 98, 30, 26);

      const result: SegmentationResult = MultiCharacterSegmenter.segment(
        rgba, width, height, MultiTextLayout.VERTICAL, false
      );
      expect(result.regions.length).assertEqual(3);
      expect(result.layout).assertEqual(MultiTextLayout.VERTICAL);
      expect(result.regions[0].y < result.regions[1].y).assertEqual(true);
      expect(result.regions[1].y < result.regions[2].y).assertEqual(true);
    });

    it('blankImageReturnsNoRegions', 0, () => {
      const rgba: Uint8Array = makeRgba(80, 60);
      const result: SegmentationResult = MultiCharacterSegmenter.segment(
        rgba, 80, 60, MultiTextLayout.AUTO, false
      );
      expect(result.regions.length).assertEqual(0);
    });


    it('segmentsGrayBackgroundHorizontalCharacters', 0, () => {
      const width: number = 150;
      const height: number = 70;
      const rgba: Uint8Array = makeRgba(width, height, 185);

      // 灰纸 + 渐变光照，验证多字分割也会切换到局部对比度通道。
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const value: number = Math.max(
            0,
            Math.min(255, 170 + Math.round(55 * x / (width - 1)) + (y % 7) - 3)
          );
          fillRect(rgba, width, x, y, 1, 1, value);
        }
      }

      const centers: number[] = [27, 75, 123];
      for (let i = 0; i < centers.length; i++) {
        const cx: number = centers[i];
        fillRect(rgba, width, cx - 12, 24, 24, 3, 25);
        fillRect(rgba, width, cx - 1, 15, 3, 38, 20);
        fillRect(rgba, width, cx - 10, 42, 20, 3, 30);
      }

      const result: SegmentationResult = MultiCharacterSegmenter.segment(
        rgba, width, height, MultiTextLayout.HORIZONTAL, false
      );
      expect(result.regions.length).assertEqual(3);
      expect(result.regions[0].x < result.regions[1].x).assertEqual(true);
      expect(result.regions[1].x < result.regions[2].x).assertEqual(true);
    });
  });
}
