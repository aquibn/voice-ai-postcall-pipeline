# Submission Cover Note

**The bet I made**: Continuous token bucket refill over sliding window rate limiting — because at 100K burst calls, sliding windows create a thundering herd at the reset boundary. Every blocked task retries simultaneously. A continuous bucket staggers them naturally with zero coordination.

**The hardest constraint I found**: 90K TPM ÷ 1,500 tokens/call = 60 calls/minute ceiling. A 100K-call campaign takes 28 hours to drain regardless of how many workers you add. This isn't a queue problem — it's a provider limit that needs to be surfaced to the business, not hidden.

**What I explicitly did not build**: Two-stage LLM classification (fast call_stage check before full analysis). It would save ~40% tokens but requires production data on call_stage distribution to tune safely. A misclassified "rebook_confirmed" call that skips entity extraction is worse than the token cost it saves.

**The question I want your answer to**: Is the 90K TPM limit per API key, or per OpenAI organisation? If you have multiple keys, the entire budget model changes — we'd pool across keys instead of blocking against one, and the 28-hour ceiling becomes negotiable.
