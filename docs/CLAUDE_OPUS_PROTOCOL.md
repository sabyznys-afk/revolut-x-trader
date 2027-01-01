# Protocol: Claude Opus 5.6 as an independent investment analyst

Written and committed on 2027-01-01, before any provider's answer on this sample was produced or scored.

Question: can Claude Opus 5.6 forecast these markets well enough to trade, and is it better than Gemma 4 12B, the
quantitative model and combinations of them? "No" and "cannot tell yet" are acceptable answers.

Paper research only. No forecast made here can reach a paper account, the running seven-day session or an exchange.

## Contamination

- Anthropic lists October 2026 as both the reliable knowledge cutoff and the training data cutoff of `claude-opus-5-6`
  ([models overview](https://platform.claude.com/docs/en/about-claude/models/overview)). Its forecasts for anything
  earlier are treated as contaminated and are not scored. Hiding the price chart would not change that.
- The retrospective sample therefore starts on 1 November 2026. A stated cutoff is not proof that nothing later was
  seen, so five memory questions are asked as well. Correct answers about November or December would invalidate the
  sample for Claude. Blank answers prove nothing.
- Claude gets no tools and no browsing. Packets hold only facts available at the decision time; outcomes are never
  sent. Article excerpts come from today's archive and could have been edited after publication.
- This study was built with Claude Code, which also runs on Claude Opus 5.6 and has seen results for 2026. Its opinions
  are not forecasts and are not used as a substitute for API answers.
- Forward forecasts stored before the outcome exists (2027 onward) are the strongest evidence. Everything below is
  weaker.

## Sample, fixed

- 80 events from 1 November to 24 December 2026: all 41 that two outlets had carried and that do not merely describe a
  past price move, plus 39 single-outlet events drawn with seed 11. At most one per coin and hour. Each entry leaves
  168 hours of prices.
- SHA-256 of the local packet file: `b2c907d2575891a45b316b9d073ae369b887573159f00570afc769dcf9c31f99`.
- Every provider gets the same packet text and is scored on the same entry (open of the next hour), exits (1, 4, 24,
  72 and 168 hours later) and costs (0.26% per round trip).

## Arms

| Arm | Input | Calls per event |
|---|---|---|
| A `claude_single` | packet | 1 |
| B `claude_quant_features` | packet, calculated features and regime; not the quantitative forecast | 1 |
| C `gemma_single` | packet, same instructions | 1 |
| D `quant` | the shadow strategy's model specification, refitted on outcomes finished before 1 November | 0 |
| E `..._single+quant_consensus` | average of both probabilities; BUY only if the analyst says BUY and the quantitative forecast leans up with a positive expected return at 24 hours | 0 extra |
| F `claude_committee` | bull and bear answer separately, the chair sees both | 3 |

Reference: class frequencies before November 2026. Claude runs with effort `medium`, no tools, no fallback model and
prompt `analyst_v1`. An unusable answer (refusal, cut off, wrong format, impossible numbers) is counted and dropped,
never repaired or asked again. Gemma's decoder gets explicit number and length limits that Claude's API does not accept.

## Scoring

- Primary: log loss at 24 hours, paired on the same events, 90% interval from resampling whole weeks, Holm adjustment
  over all pairs.
- Secondary: Brier score, calibration, directional accuracy, rank correlation, BUY precision, coverage, net return,
  profit factor and drawdown at 24 hours, each analyst's own plan with its stop and target (the stop counts if both
  were touched), the quarter of events each provider likes best, other horizons, breakdowns with at least 10 events,
  API cost per forecast and net result per dollar on EUR 200 positions.
- "Better" needs a paired interval that excludes zero and an adjusted p-value below 0.05 at the primary horizon. A lead
  at one other horizon or in one category is reported as exactly that.
- Prompts, effort, sample and rules are not changed after scoring. A changed version is a new experiment on new events.

## Known limits

- 80 events in nine calendar weeks, one falling market (every event is in the bear regime) and 67 of 80 on Bitcoin.
  Events in the same week share most of their outcome, and the 72 and 168 hour windows overlap. Only a very large
  difference could be proven. A lead here is a reason to keep collecting, not a validated edge.
- No comparison between market regimes is possible.
- November and December 2026 belong to the period on which the quantitative study was already evaluated. Nothing is
  selected or tuned on it here, but the quantitative scores on it are not fresh evidence.

## When Claude could become the primary analyst

All of these, on forward forecasts only: at least 200 resolved events over at least 12 weeks; at least 50 BUYs; log loss
better than both the class frequencies and the quantitative model with an interval above zero; mean net return per BUY
after market costs *and* API cost with an interval above zero; still positive without the three best trades. Until then
its decision is stored as NO_TRADE and its view as a hypothesis.

## Deviations

Recorded on 2027-01-01, before any provider's answer had been scored.

1. **Claude runs through Claude Code instead of the API.** No API key is available. The project owner decided to run
   arm A through the Claude desktop app they already use; arms B and F wait. The model id (`claude-opus-5-6`), effort
   (`medium`), instructions, packet text, answer format and validator are the ones fixed above. Differences:
   - Each event goes to its own new agent, whose only tool returns the answer. No agent sees another event or this
     study's conversation.
   - The app adds its own text: a line above the packet saying that a script produced it, general rules, the working folder's name, today's date and an index of the owner's
     project notes. Repeated checks with one invented event listed what is visible. No market data and no
     conversation is, but one index line says that an "AI prediction study ... found no edge". It could not be removed
     for this session. It may push Claude towards even odds and NO_TRADE, so few BUYs here are not clean evidence of
     caution, and a weak result is not clean evidence against the API version.
   - The app may ask the model again if an answer does not fit the format. The API provider would not.
   - Use counts against a subscription, so there is no bill per forecast. Cost is estimated from token counts at list
     prices. Because of this and the added text, results may differ from the API's.
2. **Technical failures are asked again.** The fixed rule covers unusable *answers*. Gemma's local server ran out of memory
   and returned no answer for some events. Events with no answer are asked again; answers, usable or not, are not.

Added later the same day, when Claude and the quantitative model had been scored but Gemma had not:

3. **Gemma stops at 58 of 80 events.** The run kept exhausting the computer's memory and the project owner ended it. Every
   comparison with Gemma uses the 58 events both answered.
4. **The memory questions were not put to Claude.** Results: [CLAUDE_OPUS_EVALUATION.md](CLAUDE_OPUS_EVALUATION.md).
