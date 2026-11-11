# Hinglish writing rules

For the writer, the critic and the judge. Hinglish is Hindi sentence structure
with the English words urban Indian speakers really use in daily speech.

## Register

- Two friends on a trip, talking to each other, with the listener overhearing.
- Hindi grammar carries every sentence. Verb endings, postpositions and word order are Hindi.
- English only where people really say it in English: experience, entry, ticket, timing,
  photo, actually, basically, honestly, seriously, plan, show, ride, place, feel, vibe,
  dance, serve, must-try, okay, wait.
- About 20–35% of words in English. Fewer than 15% sounds like a news bulletin; more than 45%
  sounds like English with Hindi sprinkled in. (Starting values; tune with Parth's ratings.)
- Address each other as तुम, never आप. Never यार more than twice an episode.

## Never

- Bookish Hindi. Blocklist (grow it): आगंतुक, पुनर्निर्माण, मंत्रमुग्ध, प्रामाणिक, अविस्मरणीय,
  दर्शनीय, समृद्ध, धरोहर, अद्भुत, विरासत, सांस्कृतिक, पर्यटक, कृपया, ध्यान दें, अत्यंत, मनमोहक.
- Translated English idioms: "दिल जीत लेगा", "जादू बिखेर देगा", "आपके पैरों तले ज़मीन".
- Brochure lines: "a must-visit", "rich culture and heritage", "pure magic", "feast for the senses".
- Long sentences. No sentence over about 25 words; no turn over about 45 words.

## Writing it down for the voice engine

- Names of places, dishes, people and local words in Devanagari: चोखी ढाणी, दाल बाटी चूरमा, मनुहार.
- English words in Latin letters (the "mixed" form) unless Phase 2 picks another form;
  config/languages/hing.yaml holds the winning form.
- Years spoken the English way, in words: "Nineteen ninety". Small numbers in Hindi words: बीस, तीन.
- No digits anywhere.
- Ellipsis (…) for a real pause, at most once per turn.

## Examples

Bad (bookish, translated):
> यह हर आगंतुक को राजस्थान की समृद्ध संस्कृति का प्रामाणिक स्वाद देता है।

Good:
> ये basically एक पूरा experience है, जहाँ तुम्हें असली राजस्थान का taste मिलता है।

Bad (English with Hindi sprinkled):
> This place gives you the real Rajasthan, yaar, it's totally amazing.

Good (reaction, short, a question back):
> रुको रुको! तो ये सिर्फ़ tourist spot नहीं है?

Good (fact inside a moment):
> सुनो ज़रा… वो ढोल सुनाई दे रहा है? वहाँ कालबेलिया चल रहा है। और पता है, इसे UNESCO ने list किया है।
