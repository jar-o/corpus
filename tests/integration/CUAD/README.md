# Case study: CUAD contracts

The [Contract Understanding Atticus Dataset (CUAD) v1](https://www.atticusprojectai.org/cuad) is a set of 510 commercial contracts filed with the SEC. They are split across `Part_I`, `Part_II` and `Part_III`, then sorted into folders by contract type (`IP`, `License_Agreements`, `Service`, and so on). Unlike the [Federalist Papers](../federalist/README.md), these documents aren't something Claude knows by heart. They are long, dense, mostly PDF, and nearly all written in the same legal boilerplate. A keyword like "intellectual property" shows up in hundreds of them.

That makes this a test of *finding* the right document, not recalling it. Over 3 benchmark pairs run with matched cache state, `corpus` cut cost by **28–40%**, tokens by **59%**, turns by **63%** and time by **37%**:

| compare | claude | claude+corpus | savings
|---|---|---|---
| Cost, as billed | $0.2424 | $0.1445 | 40.4%
| Cost, cache-neutral | $0.2173 | $0.1562 | **28.1%**
| Tokens | 128,885 | 53,077 | 58.8%
| Turns | 9.0 | 3.3 | 63.0%
| Time | 52.6 s | 33.3 s | 36.8%

*Means of 3 runs each, Opus 5.5, `bench.sh` run 2026-11-30.*

The billed figure is flattered by cache luck, which helped the corpus side more. The **cache-neutral** figure re-prices every run as if caching had behaved perfectly within the run and never carried over from an earlier run (see [Metrics](#metrics)). That makes 28% the conservative number. The token, turn and time savings don't depend on caching at all.

## Test setup

The benchmark is `bench.sh`. It runs from two folders that hold the same 510 PDFs:

| Folder | Contents | Used for |
|---|---|---|
| `./CUAD_v1/` | `full_contract_pdf/` only | straight runs ("claude alone") |
| `./CUAD_v1-corpus/` | `full_contract_pdf/` + `.corpus-out/` | corpus runs |

```bash
cd tests/integration/CUAD
./bench.sh -n 3                    # 3 pairs; writes bench-<UTC timestamp>/
./bench.sh -s bench-20261130-201341 # re-print the summary from existing logs
```

The prompt is open-ended on purpose. It doesn't name a contract, a clause or a folder, so Claude has to decide what "textbook" means and where to look:

```text
straight:  pull from this set of documents a textbook example of IP ownership and summarize it
corpus:    use the command 'corpus --find' for the following prompt and answer from its output
           first if you can, following any file references it outputs to go deeper. the prompt:
           pull from this set of documents a textbook example of IP ownership and summarize it
```

### Keeping the cache fair

Earlier single runs (see [History](#history-why-the-first-runs-were-misleading)) showed that prompt caching can move a run's cost by $0.10, which is as big as the effect being measured. `bench.sh` controls for that:

- **Identical flags for every call.** Only the folder and the `-p` text differ:
  ```text
  --model claude-opus-5-5 --tools Bash,Read,Grep,Glob --permission-mode auto
  --allowedTools Bash(corpus:*) --strict-mcp-config --mcp-config {"mcpServers":{}}
  --exclude-dynamic-system-prompt-sections --no-session-persistence
  --output-format stream-json --verbose
  ```
  `--exclude-dynamic-system-prompt-sections` moves the per-folder parts of the system prompt (cwd, memory path, environment) into the first user message. That way both folders share one cached tools + system-prompt prefix (about 5,100–5,300 tokens). `--strict-mcp-config` with an empty config keeps MCP tool definitions out of both runs.
- **A warm-up in each folder before every pair** ("reply with ok", about $0.002 once the cache is warm). Neither run pays the system-prompt cache write that the other skips.
- **Alternating order** (straight → corpus, then corpus → straight, …) so neither side always benefits from going second.
- **A warm-start check.** Each run's first API call is inspected, and a run that wrote more than 5,000 tokens to the cache is flagged COLD. All 6 runs here started warm.

### Metrics

| Column | Meaning |
|---|---|
| `cost` | What the API billed (`total_cost_usd`). |
| `adj_cost` | `cost` with a COLD first call re-priced as if it had been warm. Same as `cost` in this benchmark. |
| `neutral` | Cost as if the cache behaved perfectly *within* the run and never helped *across* runs. Call 1 is priced as billed. Each later call reads the previous call's whole context from cache and writes only the new tokens. This removes mid-run cache misses and hits on earlier runs' identical prefixes. |
| `tokens` | Input + cache writes + cache reads + output, summed over all calls. A cache hit or miss only moves tokens between "write" and "read", so this total doesn't depend on caching. |

Opus 5.5 is priced at $4 per million input tokens and $20 per million output tokens. Cache reads are $0.20 per million, and 1-hour cache writes are 2× input, so $8 per million.

## Results

Raw logs, answers and summary.

| Run | Order | Cost | Neutral | Tokens | Turns | Time | Denials | Contract chosen |
|---|---|---:|---:|---:|---:|---:|---:|---|
| straight 1 | 1st | $0.3548 | $0.2521 | 151,436 | 11 | 65.8 s | 0 | Armstrong Flooring / AHF (carve-out) |
| corpus 1 | 2nd | $0.2195 | $0.1971 | 70,254 | 4 | 40.7 s | 0 | Motorola → Zebra (asset sale) |
| corpus 2 | 1st | $0.1519 | $0.1501 | 44,726 | 3 | 33.9 s | 0 | Motorola → Zebra |
| straight 2 | 2nd | $0.1624 | $0.2171 | 81,283 | 6 | 40.1 s | 0 | Visualant / Turpin (invention assignment) |
| straight 3 | 1st | $0.2099 | $0.1827 | 153,936 | 10 | 52.1 s | 1 | Visualant / Turpin |
| corpus 3 | 2nd | $0.0622 | $0.1215 | 44,252 | 3 | 25.3 s | 0 | Motorola → Zebra |
| **straight mean** | | **$0.2424** | **$0.2173** | **128,885** | **9.0** | **52.6 s** | | |
| **corpus mean** | | **$0.1445** | **$0.1562** | **53,077** | **3.3** | **33.3 s** | | |

Totals by token type across the 3 runs of each kind:

| Type | Rate per million | Straight tokens | Straight cost | Corpus tokens | Corpus cost |
|---|---:|---:|---:|---:|---:|
| Input (uncached) | $4.00 | 6,125 | $0.0245 | 20 | $0.0001 |
| Cache write (1h) | $8.00 | 53,471 | $0.4278 | 36,477 | $0.2918 |
| Cache read | $0.20 | 316,481 | $0.0633 | 116,820 | $0.0234 |
| Output (incl. thinking) | $20.00 | 10,578 | $0.2116 | 5,915 | $0.1183 |
| **Total** | | **386,655** | **$0.7271** | **159,232** | **$0.4336** |

## Findings

### 1. The saving comes from fewer turns, not smaller context

Both kinds of run finish with similar context sizes: about 21,000–25,000 tokens for straight runs and 18,000–23,000 for corpus runs. The difference is how many calls it took to get there.

- **Straight runs averaged 9 turns.** Each one spent 3 calls just orienting: `ls`, `find . -type d`, `ls Part_*/IP`, `which pdftotext`. Then it ran `pdftotext` over IP agreements, sized them up, and read one or two in full. Every call re-reads the growing context, so cache reads were 2.7× the corpus side's.
- **Corpus runs averaged 3.3 turns.** Each one ran `corpus --find` first, then went straight to one file and line range with `sed -n`.

Every corpus run's first `--find` result put Zebra at #1. Claude then read the Zebra agreement's title block (lines 1–30) and §2.1 (around lines 370–420) to fill in what the excerpts didn't cover. Runs 2 and 3 also read the "Assigned IP" definition (lines 53–60), and run 1 also read the license-backs (lines 526–560). That matches the "follow file references" instruction.

Output was cheaper too: 5,915 output tokens vs 10,578, because Claude did less reasoning about where to look.

### 2. The billed numbers include cache luck in both directions

All six runs started warm, so the start-of-run fix worked. Within a run and between runs, though, the cache still moved costs around:

- **A mid-run cache miss cost straight 1 an extra $0.10.** On its 5th call, it read 0 tokens from the cache and rewrote its entire 12,778-token context. The previous call had cached that prefix moments earlier, so this was a miss on the cache side, not a change in the prompt.
- **Corpus 3 got about $0.06 free from corpus 2.** All three corpus runs issued the same command (`corpus --find "textbook example of IP ownership"`), and `corpus` returns the same output every time. So corpus 3's second call had exactly the same prefix as corpus 2's and was served entirely from cache (15,959 tokens read, 0 written).
- **Straight 3 also reused straight 2's first two calls,** whose `ls` commands were identical, but the straight runs diverged sooner.

This is a real, asymmetric effect of how corpus works. Because `corpus --find` is deterministic, repeated similar questions *do* get cheaper in practice. But it isn't a fair head-to-head comparison, so the README leads with the cache-neutral figure: **28.1%**.

### 3. Corpus runs were more consistent

- **All 3 corpus runs picked the same contract,** Motorola → Zebra (`Part_III/IP`), and gave much the same summary each time: categories of IP, a present-tense "hereby assigns" clause with goodwill, a moral-rights waiver, a license fallback where law blocks assignment, a procedure for disputed patents, and license-backs.
- **The straight runs picked 2 different contracts:** Armstrong Flooring once, and the Visualant / Turpin invention-assignment agreement twice.
- **Costs varied less on the corpus side.** Neutral costs ranged $0.12–$0.20, against $0.18–$0.25 for straight runs.

Both sides' choices hold up. Visualant / Turpin is arguably the purer "who owns what you create" example: about 2,000 words with a present assignment of future work. Zebra is the classic corporate assignment clause.

This time the straight runs globbed `Part_*/IP` and considered all 17 IP agreements, an improvement over the [first single run](#history-why-the-first-runs-were-misleading), which only browsed `Part_I/IP`. They still never looked outside the `IP` folders. In an earlier run, `corpus` surfaced an employee IP clause filed under `Part_III/Service` (Bicycle Therapeutics), which the straight approach can't find.

### 4. Friction

- **Straight 3 had one denial.** Auto mode blocked `mkdir -p /tmp/cuad_ip && pdftotext … /tmp/cuad_ip/…`, and Claude retried writing to stdout.
- **No corpus run was denied.** With `--permission-mode auto` on both sides, Claude reads `.corpus-out/text/*.txt` with `sed`. In earlier runs, `--allowedTools "Bash(corpus:*)"` alone blocked that.
- **Straight runs need `pdftotext`.** Corpus runs read the pre-extracted text in `.corpus-out/text/`.

## Example answers

### Claude alone (straight 3)

> The best textbook example of IP ownership in this set is the **Visualant / Kenneth Turpin Intellectual Property Agreement**, dated June 16, 2004. It's at `full_contract_pdf/Part_II/IP/KNOWLABS,INC_08_15_2005-EX-10-INTELLECTUAL PROPERTY AGREEMENT.PDF` (filed as an exhibit by Know Labs, Visualant's later name).
>
> I picked it because it's short (about 2,000 words) and deals with almost nothing but ownership. It reads like a model "invention assignment" agreement between a company and the person who develops its technology. Most of the other IP agreements in the folder are spin-off or carve-out deals between corporations, running 5,000 to 20,000 words, where ownership is mixed in with cross-licenses.
>
> **Key definitions (§1):**
> - **"Work"** covers all inventions, discoveries, designs, improvements, software, trade secrets, know-how and derivative works that Turpin creates or contributes to, alone or with others.
> - **"Work Product"** is any Work created during Turpin's employment that relates to the company's present or foreseeable business or R&D, or that results from work he did for the company. It doesn't matter whether it was done during working hours or on or off the premises.
> - **"Intellectual Property Rights"** is defined broadly: copyrights, design rights, trademarks, trade secrets, patents and other proprietary rights.
>
> **The ownership provisions:**
> 1. **Ownership by the company (§2):** All Work Product is treated as made for the company, and the company is its exclusive owner along with all IP rights in it.
> 2. **Present assignment (§2):** Turpin "does hereby assign [and] transfer" all existing rights, and also "does hereby assign" future rights, with each assignment effective at the moment the work is created. Saying "hereby assigns" instead of "agrees to assign" is the textbook drafting move, because the transfer happens automatically without a later document.
> 3. **Moral rights waiver (§2, §5):** Turpin irrevocably waives his moral rights.
> 4. **Record-keeping and disclosure (§3):** Turpin must keep current records of how the Work Product was created. Those records belong to the company and must be disclosed to it promptly.
> 5. **Further assurances (§4):** Turpin must sign any patent applications, assignments or other filings the company needs to secure its rights in any country, during the agreement and afterwards. The company pays the expenses, but Turpin gets no extra compensation.
> 6. **No contest (§5):** Turpin may not challenge the company's ownership or help anyone else do so. He also may not register IP in the Work Product anywhere without the company's written approval.
> 7. **Return of property (§6):** All Work Product and company property must be handed back when the company asks or when his employment ends.
>
> *(Full answer, including boilerplate and an alternative pick, in `straight-3.answer.md`.)*

### Claude + corpus (corpus 2)

> **Source:** `.corpus-out/text/full_contract_pdf/Part_III/IP/ZEBRATECHNOLOGIESCORP_04_16_2014-EX-10.1-INTELLECTUAL PROPERTY AGREEMENT.PDF.txt`
>
> `corpus --find` ranked this document first for IP ownership. It's a good teaching example because it covers almost every part of moving IP ownership from one company to another.
>
> **Context (lines 1–30):** Dated April 14, 2014, between Motorola Solutions (Seller) and Zebra Technologies (Purchaser). It sits alongside a Master Acquisition Agreement under which Zebra bought a Motorola business unit, including the shares of certain "Acquired Companies." This agreement is the piece that decides who owns and who may use the business's IP after closing.
>
> 1. **IP is split into clear categories** (Art. I, around L30–60): "Acquired Company IP" goes to Zebra with the companies; "Assigned IP" (copyrights, patents, know-how, software, trademarks, plus anything formerly owned by or used *exclusively* in the business) is transferred outright; "Assigned Know-How" covers know-how created by the business's employees.
> 2. **A present-tense assignment** (§2.1(b)(i), around L385–394): Seller "hereby sells, assigns, transfers, conveys and delivers all its right, title and interest" in the Assigned IP, including the goodwill attached to the trademarks (a trademark assigned without its goodwill can be invalid) and all "Ancillary IP Rights."
> 3. **Moral rights waiver:** Motorola waives creators' rights of attribution, integrity and disclosure in the copyrights, and transfers any such waivers to Zebra.
> 4. **A fallback for laws that block assignment** (§2.1(b)(ii)): Motorola assigns as much as the law allows and gives Zebra an exclusive, irrevocable, perpetual, worldwide, royalty-free, sublicensable license as close to ownership as possible.
> 5. **A process for unclear patents** (§2.1(b)(iii), around L400–420): within 45 days, Motorola lists patents with mixed inventorship, and the parties decide ownership in good faith.
> 6. **Licenses in both directions** (§2.1(c)/(d)), plus delivery of the documents and software needed to use the transferred IP (around L759–766).
>
> **Other examples in the results:** Babcock & Wilcox (Art. II, a similar spin-off agreement) and TouchStar's reseller agreement (§7.1, where the reseller acknowledges TouchStar's ownership and assigns back anything it might be "deemed" to own).

## History: why the first runs were misleading

Before `bench.sh`, this case study compared single runs made with the old `dbgstraight` and `dbgcorpus` shell functions. Those runs used different flags (`--permission-mode auto` vs `--allowedTools "Bash(corpus:*)"`), so they had different system prompts and couldn't share a cache:

| Run | Wrapper prompt | Cost | Tokens | Turns | First call | Chose |
|---|---|---:|---:|---:|---|---|
| claude alone | n/a | $0.2802 | 263,642 | 9 | **warm** (2 min after two identical attempts) | Cerence (Nuance spin-off) |
| corpus, run 1 | "answer from its output first" | $0.2107 | 79,227 | 3 | cold: $0.109 system-prompt write | Zebra (excerpts only) |
| corpus, run 2 | + "following any file references… to go deeper" | $0.2722 | 156,954 | 5 | cold: $0.111 system-prompt write | Bicycle Therapeutics §15 (`Part_III/Service`) |

Corpus run 2 looked only 2.9% cheaper, but about $0.10 of that gap came from the straight run starting warm. Re-pricing corpus run 2's cold first call as warm brought it to about $0.169, roughly 40% cheaper. The run also had a denied `grep`/`sed` call, because `Bash(corpus:*)` didn't allow reading files. Those two problems are why `bench.sh` uses identical flags, warm-ups and `--permission-mode auto` on both sides.

That history also shows what `corpus` can find that folder browsing can't. Corpus run 2's best match was an employment agreement's IP clause (Bicycle Therapeutics, `Part_III/Service`). The straight approach never looks for it, because it lives outside every `IP` folder.