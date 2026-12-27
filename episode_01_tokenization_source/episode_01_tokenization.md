# How LLM Inference Actually Works
## Episode 01 — From Text to Tokens

**One question:** How does an LLM turn the text we type into numbers it can process?

**Audience:** Beginners who know what an LLM is. No linear algebra, machine learning, or Python experience required.

**Target duration:** 8–10 minutes, including a short live demonstration.

**Recording guide:** Display the headings, diagrams, tables, and code. Use the speaker notes as narration (do not show them in the recording). All figures are also supplied as editable SVG files in the accompanying source package. The Mermaid diagrams below can be edited directly in Markdown.

**Data labels:** **REAL** = published output for a named tokenizer; **TOY** = deliberately invented teaching example; **CONCEPTUAL** = a simplified explanation, not a model measurement.

---

## 1. A model does not read words
*0:00–0:55*

### On screen

```mermaid
flowchart LR
    A["Text: hello world"] --> B["Tokenizer"]
    B --> C["15339, 1917"]
    C --> D["Model + token selection<br/>BLACK BOX"]
    D --> E["Next token ID"]
    E --> F["Detokenizer"]
    F --> G["Text"]
    style B fill:#17455c,color:#fff
    style F fill:#17455c,color:#fff
    style D fill:#172236,color:#fff
```

*CONCEPTUAL workflow; the input IDs are REAL for cl100k_base.*

**Speaker notes**

When you type a message into an AI chatbot, it can feel as if the model is reading English directly. But the model's actual input is a sequence of numbers.

Before we understand how an inference engine like vLLM works, we need to understand those numbers.

My goal with this series is to explore the systems behind AI, starting with simple ideas and gradually building toward real inference engines. I want to understand how these systems work, build small versions of them, and share what I learn along the way.

Today, let's treat the model as a black box. We give it token IDs, and the generation system selects one new token ID. Technically, the Transformer produces scores and a separate selection step chooses an ID. We will leave all of that inside the box for now.

Our only focus today is the bridge between text and numbers: the tokenizer.

---

## 2. What exactly is a token?
*0:55–2:05*

### On screen

```mermaid
flowchart TB
    A["hello world"] --> B["hello"]
    A --> C["␠world"]
    B --> D["15339"]
    C --> E["1917"]
    style A fill:#172236,color:#fff
    style B fill:#17455c,color:#fff
    style C fill:#17455c,color:#fff
    style D fill:#15584e,color:#fff
    style E fill:#15584e,color:#fff
```

**REAL:** cl100k_base. The symbol ␠ represents an actual space; it is not part of the text.

| Token piece | Token ID |
|---|---:|
| `hello` | 15339 |
| ` world` | 1917 |

**Token ≠ word. Token ID ≠ meaning.**

**Speaker notes**

Let's start with a concrete example: “hello world.”

Using the tokenizer called cl100k_base, the text is represented by two token IDs: 15339 and 1917.

The first token contains “hello.” The second contains a space followed by “world.” Notice that the space belongs to the second token.

A token is a piece of the original text, or more precisely, in this tokenizer, a piece of its byte representation. A token can correspond to a complete word, a fragment of a word, punctuation, or whitespace.

A token ID is just a number that identifies a piece in the tokenizer's vocabulary. It is like the number of an entry in a dictionary. The number 15339 is not a measurement of how meaningful the word “hello” is. And the model does not treat a larger ID as a more important word.

This distinction is important: the token is the piece; the ID is its identifier.

---

## 3. Why not just use words or individual characters?
*2:05–3:10*

### On screen

| Approach | Example | Main limitation |
|---|---|---|
| One token per word | `play` · `playing` · `playful` | Many distinct entries; unseen words |
| One token per character | `p` · `l` · `a` · `y` · `i` · `n` · `g` | Longer sequences |
| Subword pieces | `play` · `ing` | A practical compromise |

*TOY segmentation, not output of a named real tokenizer.*

**Speaker notes**

Why not simply split every sentence into words?

Imagine keeping one dictionary entry for every possible word. We would need entries for names, spelling variations, technical terms, and words that haven't even been invented yet. That vocabulary would be difficult to manage.

We could go to the opposite extreme and use individual characters. That would make the basic vocabulary small, but a long paragraph would become a very long sequence of IDs.

Many modern language models instead use subword tokenization. Common pieces can be stored as larger tokens, while less familiar text can be expressed using smaller pieces. For example, a toy tokenizer might represent “playing” as “play” and “ing.”

The exact split is learned from data, not from an English grammar rule. A tokenizer is trying to encode text efficiently using a finite vocabulary. It does not need to understand the meaning of the sentence.

---

## 4. Where does the vocabulary come from?
*3:10–4:35*

### On screen — Byte Pair Encoding (BPE), in miniature

```mermaid
flowchart LR
    A["p | l | a | y<br/>p | l | a | y | s"] --> B["pl | a | y<br/>pl | a | y | s"]
    B --> C["pla | y<br/>pla | y | s"]
    C --> D["play<br/>play | s"]
    style A fill:#172236,color:#fff
    style B fill:#17455c,color:#fff
    style C fill:#17455c,color:#fff
    style D fill:#15584e,color:#fff
```

*TOY: two training words, three possible merge rounds; ties are broken in the displayed order.*

| Vocabulary grows |
|---|
| Initial pieces: p, l, a, y, s |
| Add pl |
| Add pla |
| Add play |

**Train once → reuse vocabulary and merge priorities during encoding.**

**Speaker notes**

One popular approach is called Byte Pair Encoding, or BPE.

Here is a deliberately tiny example. Imagine our training text contains the words “play” and “plays.” We start with small pieces. In this example, those are single characters.

Look at neighboring pairs. The pair p and l appears in both words. We can combine it into a new piece, “pl.” Then we can merge “pl” and “a” into “pla,” and finally “pla” and “y” into “play.”

Real BPE training typically starts from characters or bytes and repeatedly merges frequent adjacent pairs across a much larger corpus. The toy example uses a particular tie-breaking order so that we can see the process clearly.

Training creates a vocabulary and an ordered set of merge rules. When we later encode a new message, the tokenizer applies its existing rules. It does not retrain itself or invent a new ID every time you type a new sentence.

BPE is one common family of algorithms, not the only one. For today's purpose, understanding this idea is enough.

---

## 5. Why does the same text have different token IDs?
*4:35–5:40*

### On screen

**REAL — two published tokenizer test cases**

| Input: hello world | First token ID | Second token ID |
|---|---:|---:|
| GPT-2 tokenizer | 31373 | 995 |
| cl100k_base | 15339 | 1917 |

**REAL — same text, different sequence lengths**

Input: `2 + 2 = 4`

| r50k_base | cl100k_base |
|---|---|
| `2` · `␠+` · `␠2` · `␠=` · `␠4` | `2` · `␠+` · `␠` · `2` · `␠=` · `␠` · `4` |
| **5 tokens** | **7 tokens** |

*␠ denotes a space. Sources: tiktoken tests and OpenAI Cookbook.*

**Speaker notes**

A common misconception is that there is a universal token number for every word. There isn't.

Here are two real tokenizers. Both encode “hello world” as two tokens, but the IDs are different. Each tokenizer has its own vocabulary and ID assignments.

The next example shows that even the token count can differ. The exact same equation takes five tokens with r50k_base and seven with cl100k_base. Some spaces are grouped with nearby characters, while others receive separate tokens.

In practice, we must use the tokenizer and configuration that match the model. Otherwise, an ID may refer to a different piece than the model expects.

There is also no universal rule that one word equals one token, or that four characters always equal one token. These are at best rough estimates for particular kinds of text.

---

## 6. What about Chinese, emoji, spaces, and new words?
*5:40–6:45*

### On screen

```mermaid
flowchart LR
    A["你"] --> B["UTF-8 bytes<br/>E4 BD A0"]
    B --> C["One or more token pieces<br/>depending on vocabulary"]
    C --> D["Token IDs"]
    style A fill:#172236,color:#fff
    style B fill:#17455c,color:#fff
    style C fill:#17455c,color:#fff
    style D fill:#15584e,color:#fff
```

*REAL UTF-8 bytes; token boundaries are CONCEPTUAL, not claimed for any particular tokenizer.*

- A token may contain all or part of a character's bytes.
- Spaces, case, punctuation, language, and formatting can affect encoding.
- Byte-level BPE can represent unfamiliar text using smaller byte pieces.

**Speaker notes**

What happens if I type Chinese, an emoji, a rare name, or a completely made-up word?

Computers represent text as bytes. For example, the Chinese character shown here is encoded in UTF-8 as three bytes. A byte-level tokenizer can represent text using pieces of those bytes.

Depending on the tokenizer, a character may fit into one token, several tokens, or a token that also contains neighboring characters. An emoji does not necessarily mean one token either.

This also explains why some individual token pieces are not valid readable text on their own. They may contain only part of a multi-byte character. The decoder needs to combine the bytes properly before displaying the complete text.

In byte-level BPE, unknown words are not inherently a problem: the underlying byte alphabet provides a way to represent unfamiliar input. Other tokenizer families may have different fallback behavior.

So if you want to know the actual token count of any language or format, measure it with the specific tokenizer rather than guessing.

---

## 7. A real tokenizer in ten lines
*6:45–8:10*

### On screen — live Python demonstration

Install once before recording:

```bash
python -m pip install tiktoken
```

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
text = "hello world"

ids = enc.encode(text)
print(ids)
print([enc.decode_single_token_bytes(i) for i in ids])
print(enc.decode(ids))
print("Token count:", len(ids))
```

**Expected output** (REAL; IDs and round trip verified against the public tests):

```text
[15339, 1917]
[b'hello', b' world']
hello world
Token count: 2
```

Try changing the input to:

- `"hello  world"` (two spaces)
- `"Hello world!"`
- `"你好，世界"`
- `"🧠"`
- `"2 + 2 = 4"`

Or change the encoding to `"gpt2"`.

**Speaker notes**

Let's make this real with a few lines of Python. We don't need to download model weights, use a GPU, or start a model server.

First, we load a particular encoding. Then we give it a string and call encode. The result is a list of integer IDs.

Next, we inspect each token's bytes. This shows us exactly where each piece begins and ends. In our example, the space comes before “world” inside the second token.

Then we call decode on the entire list, and we recover the original text. This round trip is an important property of this byte-level tokenizer for ordinary valid text. Not all tokenizer designs preserve every detail; some intentionally normalize or discard information.

Finally, we count the IDs in the list. That is the token count for this input and encoding.

Let's try an extra space, some punctuation, Chinese text, and an emoji. Notice that none of the counts needs to be predicted in advance; we can just inspect the actual output.

**Recording tip:** Run the companion demo.py before recording, with internet access for the initial encoding files if needed. The lesson's published examples are verified against documented outputs; this environment did not execute tiktoken.

---

## 8. Why can a chat message contain more tokens than its visible text?
*8:10–8:55*

### On screen

```mermaid
flowchart TB
    A["User-visible message: Hello!"] --> B["Chat formatter"]
    B --> C["[USER] Hello! [END] [ASSISTANT]"]
    C --> D["Tokenizer → ID sequence"]
    style B fill:#17455c,color:#fff
    style D fill:#15584e,color:#fff
```

*TOY chat format. Bracketed markers are invented; real templates and special tokens vary by model.*

**Speaker notes**

There is one more detail. When you send a message through a chat application, the model may receive more than the words that you typed.

The inference framework can use a chat template to represent who is speaking, separate messages, and mark where the assistant should begin. Some of these markers are special tokens with their own IDs. There can also be earlier conversation messages or a system instruction.

The example on screen is just an invented format. Different models use different templates and special tokens.

That is why counting only the visible words may underestimate the complete model input. In a real serving system, you need to count the actual formatted input, using the model's tokenizer.

We will see how that input enters the inference engine in a later episode.

---

## 9. Takeaways and next episode
*8:55–9:40*

### On screen

1. **Tokenization:** text → token IDs.
2. **Generation:** token IDs → next selected token ID.
3. **Detokenization:** generated IDs → text.

**Next episode:** What happens to token IDs inside the model?

### Quick check

- Is one token always one word? **No.**
- Is a token ID universal across models? **No.**
- Can a tokenizer split a multi-byte character? **Yes, depending on its design.**
- Does encoding a prompt train the model? **No.**
- Can a model generate its answer using only the tokenizer? **No.**

**Speaker notes**

Let's return to the picture we started with.

Text becomes numbers through tokenization. The generation system takes a sequence of numbers and selects the next number. The generated numbers are then translated back into text.

Today, we did not open the model's black box. We focused on understanding the input and output representation. We learned that tokens are not necessarily words, IDs depend on the vocabulary, and a tokenizer can represent unfamiliar text using smaller pieces.

If you remember just one thing, remember this: the model works with token IDs at its interface, not directly with the text you and I see.

In the next episode, we can open the box one step further and see how a token ID becomes a vector through an embedding lookup.

Thanks for watching. I hope this series makes the engineering behind large language models a little easier to understand.

---

## References and teaching notes (not for narration)

- [OpenAI tiktoken, public encoding tests](https://github.com/openai/tiktoken/blob/main/tests/test_encoding.py) — the two “hello world” ID sequences.
- [OpenAI Cookbook, counting tokens with tiktoken](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) — published equation tokenization and byte inspection.
- [Hugging Face course: Byte-Pair Encoding](https://huggingface.co/learn/llm-course/chapter6/5) — BPE training and encoding algorithm.
- [Hugging Face Tokenizers: tokenization pipeline](https://huggingface.co/docs/tokenizers/main/en/guides/pipeline) — normalization, pre-tokenization, model-specific segmentation, and decoding.
- [Hugging Face Transformers: chat templates](https://huggingface.co/docs/transformers/main/chat_templating) — role markers and model-specific chat formatting.

**Scope intentionally excluded:** Transformer internals, logits and sampling algorithms, KV cache, prefill/decode, batching, PagedAttention, distributed inference, and performance engineering. They belong in separate episodes. A standard Transformer forward pass produces logits, not directly a selected ID; the black box combines model execution and next-token selection to keep this episode focused.
