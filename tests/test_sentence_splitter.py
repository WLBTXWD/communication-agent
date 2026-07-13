from app.sentence_splitter import SentenceSplitter


def test_streamed_punctuation_produces_complete_sentences() -> None:
    splitter = SentenceSplitter()

    assert splitter.feed("你好") == []
    assert splitter.feed("。今天天气") == ["你好。"]
    assert splitter.feed("怎么样？") == ["今天天气怎么样？"]
    assert splitter.flush() == ""


def test_long_text_uses_a_soft_break() -> None:
    splitter = SentenceSplitter(max_chars=12)

    result = splitter.feed("这是一个比较长的回答，需要在逗号处拆开继续")

    assert result
    assert result[0].endswith("，")
    assert splitter.flush()


def test_flush_returns_unfinished_tail() -> None:
    splitter = SentenceSplitter()
    splitter.feed("最后没有标点")

    assert splitter.flush() == "最后没有标点"
    assert splitter.flush() == ""
