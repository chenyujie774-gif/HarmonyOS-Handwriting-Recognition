import localUnitTest from './LocalUnit.test';
import preprocessUnitTest from './PreprocessUnit.test';
import multiCharacterSegmenterTest from './MultiCharacterSegmenter.test';

export default function testsuite() {
  localUnitTest();
  preprocessUnitTest();
  multiCharacterSegmenterTest();
}
