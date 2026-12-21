// entry/src/main/ets/services/ImageInputService.ets

import { photoAccessHelper } from '@kit.MediaLibraryKit';

/**
 * 从系统相册选择单张图片，返回图片 URI
 * @returns 选中的图片 URI（file:// 或 datashare:// 协议）
 * @throws Error 当用户取消选择时抛出异常
 */
export async function selectSingleImage(): Promise<string> {
  const options: photoAccessHelper.PhotoSelectOptions = new photoAccessHelper.PhotoSelectOptions();
  options.MIMEType = photoAccessHelper.PhotoViewMIMETypes.IMAGE_TYPE;
  options.maxSelectNumber = 1;

  const picker: photoAccessHelper.PhotoViewPicker = new photoAccessHelper.PhotoViewPicker();
  const result: photoAccessHelper.PhotoSelectResult = await picker.select(options);

  if (result.photoUris.length === 0) {
    throw new Error('未选择图片');
  }

  return result.photoUris[0];
}
