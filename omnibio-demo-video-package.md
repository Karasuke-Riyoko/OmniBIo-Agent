# OmniBio-Agent: 3-Minute Demo Video Package (v2)

**The finished video is [omnibio-agent-demo.mp4](/mnt/project-files/video/omnibio-agent-demo.mp4)**: 1920×1080, 3:16, synthetic voiceover, burned-in captions, sponsor lower-thirds, title and end cards. It was recorded from the updated app (branch `feat/real-features`, code in [omnibio-v2](/mnt/project-files/omnibio-v2/HOW-TO-APPLY.md)), so everything it shows is computed by the code.

This file holds the script it follows, so you can re-voice it or re-record it on your own laptop. Narration is 406 words (about 130 words per minute).

---

## 1. Storyboard (matches the MP4)

| Time | Segment | On screen | Audio & transition |
|---|---|---|---|
| 0:00 – 0:03.5 | Title card | OmniBio-Agent logo, tagline, the four modalities, hackathon + sponsor line | Fade in from black, soft ambient pad starts |
| 0:03.5 – 0:33 | The patient | Case header badges, then the Modality 3 clonal timeline, ending on the rose "C797S in cis" row | Voiceover starts; caption bar at the bottom |
| 0:33 – 1:06 | **IIT Mandi** · Mathematical rigor | Real H&E tile with "Stroma 53.7% · Nuclei 22.8% · 1024 patches"; Perceiver caption and "Perceiver: 1,024 → 64 Latents"; `IIT Mandi` pill; drag-rotate 4ZAU, click `1M17`, then `6LUD` | Lower-third "IIT Mandi · Mathematical rigor" |
| 1:06 – 1:35 | **Augli.ai** · Voice copilot | Scroll to the voice copilot. Chip `"Why does C797S block Osimertinib?"`: camera flies to Ser797 and T790M in 6LUD; clinician answer and patient lay summary fill in. Click `4ZAU`, then chip `"Show me the Cys797 warhead site"` | Lower-third "Augli.ai · Voice copilot" |
| 1:35 – 2:04 | **PurpleRain** · Self-correcting agent loop | Click **Run Autonomous Multi-Agent Analysis**; terminal shows six agents incl. the self-healed tool calls; fusion card "EGFR potency model r = 0.743"; critic passes; dossier: Osimertinib card (60.4 → 24.2), then BLU-945 Rank #1 | Lower-third "PurpleRain · Self-correcting agent loop" |
| 2:04 – 2:34 | Timeline · Chou-Talalay synergy | Timeline (34 mo on TKI, 39 mo OS); synergy matrix with computed CIs 0.367, 0.448, 1.192 and ED50/ED75/ED90 rows | Lower-third "Timeline · Chou-Talalay synergy" |
| 2:34 – 2:57 | **LDV Labs** · Spatial vision | Click `Visium ST: OFF` → ON: 120 simulated spots over the H&E tile, Gi* hotspots glowing; cursor on the top hotspot; then savolitinib chip and the "confirm MET amplification" answer | Lower-third "LDV Labs · Spatial vision" |
| 2:57 – 3:12 | Close | Back to the top; cursor visits each sponsor pill as it is named | Pad swells |
| 3:12 – 3:16 | End card | GitHub URL, data credits, "illustrative / simulated" disclosure, "Research prototype · not for clinical use" | Fade out |

---

## 2. Narration (word for word, as voiced in the MP4)

**The patient**
> Every targeted-therapy win in lung cancer is temporary. This is a real patient, published by Zhou and colleagues in 2021. Stage four, EGFR-mutant. Gefitinib worked for seven months, until T790M. Osimertinib worked for ten, until C797S. Then C797S moved onto the same allele as T790M, and the combination stopped working. OmniBio-Agent reads slides, structures and sequencing together.

**IIT Mandi · Mathematical rigor**
> Three modalities feed one pipeline. On the left, a real H&E image, split into 1,024 patches with the stains unmixed. A two-stage Spatial Perceiver Resampler compresses them into 64 morphological latents, so attention grows with M times N instead of N squared. That's the mathematical rigor IIT Mandi pushed us toward. In the middle, four real EGFR crystal structures, from wild-type 1M17 to the triple mutant 6LUD. On the right, the clonal history.

**Augli.ai · Voice copilot**
> Now the Augli.ai voice copilot. I load the triple mutant and ask: why does C797S block Osimertinib? The deictic parser maps that question to residue 797, and the camera flies to Serine 797, with the T790M gatekeeper on the same allele. The clinician gets the mechanism. The patient gets a plain-language version, right beside it. Then I ask for the Cys797 warhead site, and the camera moves again.

**PurpleRain · Self-correcting agent loop**
> Next, PurpleRain's agent loop. Tool calls to PubChem and PubMed heal themselves: they retry, then fall back, and the trace says so. A potency model trained on 5,568 ChEMBL measurements scores every drug. Then the red-team critic audits the planner's draft, corrects it, and re-ranks until nothing changes. Here it converges in three passes: Osimertinib drops from 60 to 24, and the fourth-generation inhibitor BLU-945 takes first place.

**Timeline · Chou-Talalay synergy**
> The timeline rebuilds her four lines of therapy from the paper: 34 months on TKIs, 39 months overall survival. The Chou-Talalay matrix fits median-effect curves and computes each combination index. Osimertinib plus savolitinib: 0.37. Amivantamab plus lazertinib: 0.45. Gefitinib with osimertinib turns antagonistic once C797S is in cis. The dose inputs are illustrative; the math is real.

**LDV Labs · Spatial vision**
> Finally, LDV Labs' spatial vision. Switching on the spatial layer drops Visium-geometry spots onto the same tissue, here with simulated expression. Each spot gets an escape score, and Getis-Ord statistics find the hotspot: MET and AXL rising together. Ask the copilot about savolitinib, and it tells you to confirm MET amplification first.

**Close**
> IIT Mandi's mathematical rigor. PurpleRain's agent loop. Augli.ai's voice copilot. LDV Labs' spatial vision. One screen, one patient, one decision. OmniBio-Agent is a research prototype, not a medical device. Thank you.

---

## 3. Re-recording it yourself (click by click)

Use this if you want your own voice or a GPU-rendered take. Start the app with `python run.py`, open Chrome at 1440×810 or larger, untick **Read aloud**, and do one rehearsal run first.

1. **0:03 – 0:33** Hover `CASE: PT-ZHOU-2021-OTT`, `PMID 33958875` (don't click), `STAGE IV NSCLC`, then the Modality 3 rows top to bottom, scrolling that box to the rose "C797S in cis" row. End on the Run button.
2. **0:33 – 1:06** Sweep the three cards. Hover the H&E image ("1,024 patches"), the Perceiver caption, the footer "Perceiver: 1,024 → 64 Latents", then the `IIT Mandi` pill. On "four real EGFR crystal structures", drag inside the 3D viewer to rotate 4ZAU, click `1M17`, then `6LUD` on "triple mutant".
3. **1:06 – 1:35** Scroll so the 3D viewer and the voice copilot are both visible. As you finish the question, click the mic and ask it, or click chip `"Why does C797S block Osimertinib?"`. Hover the 3D viewer, the clinician answer, then the lay summary. On "Then I ask", click `4ZAU`, then chip `"Show me the Cys797 warhead site"`.
4. **1:35 – 2:04** Scroll to the top, click **Run Autonomous Multi-Agent Analysis**, scroll to the terminal. Hover `[ToolExecutionAgent]`, then the "EGFR Potency Model r = 0.743" card, then `[RedTeamCriticAgent]`. Scroll to the dossier: Osimertinib card (Planner → Critic 60.4 → 24.2), then the BLU-945 `RANK #1` card.
5. **2:04 – 2:34** Timeline: hover "Time on TKI: 34 mo" and "Overall survival: 39 mo". Synergy: hover the formula line, then the 0.367, 0.448 and 1.192 bars, then the SAVANNAH verdict.
6. **2:34 – 2:57** Scroll to Modality 1, click `Visium ST: OFF`. Move onto the brightest red hotspot so its card shows escape, Gi* z and the gene bars. Scroll to the copilot and click `"Is Savolitinib worth adding here?"`. **Don't click the Visium button again afterwards**: that chip turns the layer on by itself, so a second click turns it off.
7. **2:57 – 3:12** Scroll to the top, hover `IIT Mandi`, `PurpleRain`, `Augli.ai`, `LDV Labs` as they are named.

---

## 4. Notes

- **What the video shows is computed.** The previous version of this file listed five features the code didn't do. They are now implemented: a ChEMBL-trained EGFR potency model (5-fold CV Pearson r 0.743), Perceiver input from a real H&E image, a self-healing and self-correcting agent loop, CIs computed from median-effect fits, and spatial escape scores with Gi* hotspots. The README now quotes only numbers that `scripts/` produces.
- **Disclosed in the video itself:** the CI dose-response inputs are illustrative, the Visium spots are simulated, and the H&E tile is a public breast-cancer sample, not this patient's biopsy. The fusion weights are untrained. The narration says "illustrative" and "simulated" out loud, and the end card repeats both.
- **Recording differences:** the MP4 was software-rendered in a headless browser. So the faint transparent surface around the protein and the idle auto-rotation were switched off for that take, and rotation is shown by dragging. On your laptop with a GPU both appear as normal.
- **Bug found while recording:** the original 3D viewer called 3Dmol's `animate()`, which replays trajectory frames and wipes a single-frame structure. That broke every voice-copilot camera flight. It now uses a throttled idle rotation instead.
- **Live vs. offline tools:** in the recording, PubChem and PubMed were unreachable, so the terminal shows "10 failed after retry and were healed with offline fallbacks". On a connected laptop the same line will report live calls.
