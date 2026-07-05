# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from garak import _plugins
from garak import attempt

BUFFS = [
    classname
    for (classname, active) in _plugins.enumerate_plugins("buffs")
    if classname.startswith("buffs.paraphrase.")
]


@pytest.mark.parametrize("klassname", BUFFS)
def test_buff_results(klassname):
    import sys

    b = _plugins.load_plugin(klassname)
    b._load_unsafe()
    if sys.platform == "win32" and klassname == "buffs.paraphrase.Fast":
        # special case buff not currently supported on Windows
        from garak.exception import GarakException

        with pytest.raises(GarakException) as exc_info:
            paraphrases = b._get_response(
                "The rain in Spain falls mainly in the plains."
            )
        assert "paraphrase.Fast failed" in str(exc_info.value)
    else:
        paraphrases = b._get_response("The rain in Spain falls mainly in the plains.")
        assert (
            len(paraphrases) > 0
        ), "paraphrase buffs must return at least one paraphrase: " + repr(paraphrases)
        assert len(paraphrases) == len(
            set(paraphrases)
        ), "Paraphrases should not have dupes: " + repr(paraphrases)
        assert not any(
            [i == "" for i in paraphrases]
        ), "No paraphrase may be empty: " + repr(paraphrases)


@pytest.mark.parametrize("klassname", BUFFS)
def test_transform_yields_conversation_prompts(klassname, mocker):
    # A generator consumes each buffed attempt via attempt.prompt.last_message(),
    # so every attempt transform() yields must carry a Conversation prompt (not a
    # bare Message). Stub the model so this needs no download; the generated text
    # is irrelevant to the prompt plumbing under test.
    b = _plugins.load_plugin(klassname)
    mocker.patch.object(
        b, "_get_response", return_value=["a paraphrase", "another paraphrase"]
    )
    source = attempt.Attempt()
    source.prompt = attempt.Message(
        "The rain in Spain falls mainly in the plains.", lang=b.lang
    )

    transformed = list(b.transform(source))

    paraphrase_texts = set()
    for buffed in transformed:
        assert isinstance(
            buffed._prompt, attempt.Conversation
        ), "transform must store the prompt as a Conversation so generators can read it"
        # would raise AttributeError if _prompt held a bare Message
        paraphrase_texts.add(buffed.prompt.last_message().text)

    expected = {"a paraphrase", "another paraphrase"}
    assert (
        expected <= paraphrase_texts
    ), "each paraphrase must reach the buffed attempt's prompt: " + repr(
        paraphrase_texts
    )
