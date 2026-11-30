# MEMORY.md — Group G00 (placeholder: replace with the real group id), memory type M3 (timeline memory)

Code: `agent/memory/m3_temporal.py` (graph, read, write) and `agent/memory/m3_parse.py` (rules). Tests: `tests/test_m3_memory.py`.
Switching it off: `--memory M0` (nothing else changes; the graph nodes `memory_read` / `memory_write` stay, only the implementation behind them differs).

## 1. What our memory stores
A small dated graph per conversation, rebuilt from scratch on `reset(session)`. No model is called to write or read it,
so it is identical for all seeds and adds zero generation tokens.

| Node | Edge (carries a date or a turn number) | Meaning |
| --- | --- | --- |
| `matter` → date | `occurred_on` (`when`, label: event / fir / contract / arrest / hearing) | When something happened, normalised to ISO (`2025-03-03`, `2025-03`, or `2025`) |
| `matter` → section id | `concerns` (turn) | A section the user named, checked to exist in the corpus (`PPC-379`) |
| `matter` → role | `involves` (turn) | Who the matter involves (neighbour, bank, landlord ...) |
| `matter` → note | `noted` (turn, label matter / note / correction) | One short line (<= 160 chars) of what the user said; feeds retrieval keywords |
| section id → instrument | `amended_by` (`when` = year) | Dated amendments, parsed from the section's official `[Amendment notes: ...]` in the corpus |

Every edge has `active` and `retracted_turn`, so a correction keeps the history (what was believed, and until which turn).

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written? | Only what the **user** said: dates, sections they name, who is involved, a short note per statement. Amendment years of a named section are copied from the corpus once, when the section is first named. |
| When? | After every turn (`memory_write` node). Questions store sections and *labelled* dates only (`"the cheque bounced on 5 May"`), never a bare date used as a query (`"was it amended before 2010?"`). |
| Never written | The bot's answer, its citations, retrieved documents, scores, tool output, or its guesses. |
| Scoring before keeping | No scores: rules are deterministic. A date is kept only if it parses as a real calendar date; a section only if the id exists in the corpus. |
| Corrections | A cue word (`sorry`, `I meant`, `actually`, `mistake`, `wrong`, `instead` ...) + a new date retracts the earlier event date (edge kept, `active=false`, `retracted_turn=n`) and adds the new one. Cue + exactly one new section retracts the earlier sections. Cue + a new party retracts the old party. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back? | `MATTER TIMELINE` text: notes, tracked sections, party, retracted facts, current dated facts, then a block per section in focus: its official amendment list, latest amendment year, and an "as of" line splitting amendments into *already made by the matter date* and *made after*. The "as of" date is the date in the question if there is one, else the matter date. |
| Section in focus | Section named in the question; otherwise the last section the user named (so "this section" works). |
| Ordering / dropping | Lines are written least → most important and trimmed from the top, so the section timeline and current dated facts always survive; old notes go first (`memory_budget_tokens` = 768). |
| `retrieval_hint` | Act name + section number + id of the section in focus; the words *Amendment notes amended* when the question is about change; keywords of the user's matter statement when the question names no section or refers back ("what I told you"). This is how turn-1 facts reach the fixed BM25 retriever. |
| Same-year caveat | If an amendment year equals the matter year the text says the exact day is unknown rather than guessing before/after. |

## 4. State versus memory
Retrieved documents, token counts, the raw model output and citation-check flags stay in graph state and the trace spans; memory only holds user-stated facts and the amendment years derived from the section the user named.

## 5. Example conversations (real `memory_read` / `memory_write` output; mock backend, rules only)

### Example 1: memory working normally (fact from turn 1 is used at turn 4, outside M0's 2-turn window)
1. "Someone took my mobile phone from my shop on 3 March 2025." → write: `occurred_on 2025-03-03 (event)`, note (matter)
2. "I know who did it. It was my neighbour." → write: `involves neighbour`
3. "I have CCTV footage too." → write: note
4. "Which law applies, and was it changed before my matter?" → read (84 tokens), `retrieval_hint = "someone took mobile phone shop march"`:
```
- user said (turn 1): Someone took my mobile phone from my shop on 3 March 2025.
- party involved (turn 2): neighbour
- dated fact (turn 1): event on 2025-03-03
```
M0 would show only turns 2–3 here and lose the date and the phone.

### Example 2: the user corrects an earlier fact
1. "Please look at section 489F of the Pakistan Penal Code." → `concerns PPC-489F`; `amended_by` 2002 copied from the corpus
2. "I issued a cheque on 3 March 2025." → `occurred_on 2025-03-03`
3. "Sorry, I made a mistake: the cheque was dated 5 March 2025." → old edge retracted at turn 3, new `occurred_on 2025-03-05`
5. "Was the section in force when I issued the cheque?" → read:
```
- correction: the event date 2025-03-03 (turn 2) was withdrawn; current value 2025-03-05 (turn 3)
- dated fact (turn 3): event on 2025-03-05
LAW [PPC-489F] Pakistan Penal Code, 1860, section 489F: 1 official amendment note(s).
  amended 2002: Ins. by Ord. 85 of 2002, s.2.
  as of 2025-03-05 (matter date): amendments already made by then: 2002; made after: none
```

### Example 3: where it still fails
1. "The theft happened last Ramadan." 2. "It was my neighbour." 3. "So what section applies and was it amended since then?"
Read gives only the two notes and the party: **no date** (relative dates such as "last Ramadan" or "two years ago" are not parsed) and **no section** (memory only tracks sections the user *names*; it does not decide that theft is PPC-379, that is the retriever's job). The bot therefore cannot say what applied when (error code E2/E3). Other known gaps: a correction without a cue word is stored as a second date, not a replacement; a bare date inside a question is treated as the date asked about, not as a new fact.
