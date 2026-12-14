# Turn the old phone in your drawer into your own private AI

Run Qwen4-35B, a 35-billion-parameter model, on an Android phone you already own, and use it from your laptop or anywhere else.
No subscription and no per-token bill.

**On a 2020 OnePlus Nord it writes about 12 tokens a second on code**, and it picks the same answer as the full model
87% of the time on text it never saw in tuning. All of that runs on the phone's own chip, with no GPU and no cloud.

You don't set any of it up by hand. Open your coding agent in this repo, plug in your phone and say:

> This is my phone. Get Qwen4 running on it.

## What your agent does for you

Any coding agent that can run a shell works, like Claude Code or Codex. It follows [AGENTS.md](AGENTS.md) and takes you
from a phone in a drawer to an AI you can talk to from anywhere:

1. **Checks your phone.** It reads the chip, RAM and free space, and tells you straight away if your phone can run it.
2. **Walks you through rooting.** It finds the cleanest route for your exact model and tells you what to tap on the phone.
   Unlocking the bootloader wipes the phone, so it asks before it starts.
3. **Downloads the model.** It's about 24 GB, and every file gets checked so a broken download never makes it onto the phone.
4. **Fits it to your phone.** It works out how many experts your RAM can keep in memory, picks the fastest cores and
   sets the phone up to run flat out.
5. **Starts your chat server.** The phone turns its screen off and serves the model over Wi-Fi.
6. **Sets up Tailscale with you.** You install Tailscale on the phone and sign in with the same account as your laptop,
   and the agent checks the connection works. After that you can reach your phone from anywhere.
7. **Tests it.** It runs the same eight prompts we check every release on, confirms the answers match ours word for
   word and measures your speed.

You end up with your own chat page at `http://<your-phone>:8080`, plus an OpenAI-compatible address at
`http://<your-phone>:8080/v1`, so any app that speaks the OpenAI API can run on your phone instead.

What it handles:
- **Photos.** Send a picture the OpenAI way and it answers about it. On the Nord a photo takes about 17 seconds to read,
  and a full answer comes back in about 33 seconds. See [engine/vision](engine/vision/README.md).
- **Tool calls.** Pass OpenAI `tools` and it calls them, so apps can let it read a web page or search.
- **Long chats.** 32K tokens of context.

You'll need:
- An Android phone from about 2019 on, with 10 GB of RAM or more and about 30 GB free. 12 GB of RAM gets you the Nord numbers above.
- Root. You'll unlock the bootloader and root the phone (the agent walks you through it), because the engine pins
  memory and cores the way a normal app can't, and that's where the speed comes from.
- Tailscale on the phone and on your laptop, so you can reach it from anywhere.

The model files come ready-made, and how we built them is in [PIPELINE.md](docs/PIPELINE.md) if you want to rebuild them.

## Run it on a desktop

A standard GGUF for LM Studio, Ollama or any llama.cpp app: see [docs/GGUF.md](docs/GGUF.md) (unfinished results).

## What's in here

| Folder | What it does |
|---|---|
| `engine/nord` | The engine: a small C program that runs the model on the phone's CPU, with speculative decoding built in |
| `engine/vision` | Photos: the helper that runs Qwen4's vision tower on the phone, and how fast it is |
| `quant` | How the model gets small enough to fit: 2-bit experts, tuned against the full model so quality holds up |
| `phone` | The scripts that run on the phone: chat server, start and stop, file push |
| `engine/gate` | The speed test we ship by: same prompts, two runs, and it stops if the phone gets hot |
| `calib` | Text we test quality on |
| `docs` | How every model file was made ([PIPELINE.md](docs/PIPELINE.md)) and what we tried along the way ([HISTORY.md](docs/HISTORY.md)) |
| `devices` | One profile per phone. Your agent adds yours |
| `results` | Logs from every run, so you can check our numbers |

## How it gets this fast

Qwen4-35B-A3B only uses a few billion parameters for each word it writes, so a phone can keep up if the right parts
are in memory when they're needed.
- **Small experts.** Each of the 256 experts per layer is squeezed to about 2 bits and tuned so its answers stay close to the full model.
- **Hot experts in RAM.** The ones that fire most stay in memory, and the rest load from storage when they're called. Your
  phone's RAM decides how many stay in, and the agent sets that for you.
- **Guessing ahead.** A small head guesses the next several words and the big model checks them all in one pass, so
  each pass usually gives you three or four words instead of one.
- **Shipped only when it wins.** Every change has to be faster on the phone and match the full model on held-out text before it goes live.
