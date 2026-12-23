# Ægte eller AI?

Et lille spil, hvor du gætter, om et ansigt er ægte eller lavet af AI. Til sidst ser du, om du slog et neuralt netværk.

## Hvad jeg fandt ud af
Modellen har 94,9 % rigtige på vores testsæt. Men den kaldte alle 15 nye fotos fra Pexels for AI. Jeg testede komprimering, formindskning og zoom. Kun zoom gjorde en forskel (5 ud af 15 rigtige). Mit bud er, at modellen også har lært, hvordan billederne i datasættet plejer at se ud.

## Sådan brugte jeg AI
Claude skrev koden til spillet og Python-scriptsene. Jeg valgte de ægte billeder, kørte modellen på AAU's AI-Lab og testede spillet.

## Hvad jeg ville gøre anderledes
Teste modellen på billeder fra andre kilder meget tidligere, og træne den på mere blandede billeder.

## Filer
- `index.html`: spillet
- `data.js`: modellens svar på de 30 billeder
- `python/`: scripts, der valgte billeder, kørte modellen og testede, hvorfor den tog fejl

Modellen er trænet sammen med min gruppe i et semesterprojekt på AAU og ligger ikke her. De ægte fotos er fra Pexels.
