CineMatch reference repairs
27 November 2026

The supplied seven-page PDF has four unresolved bibliography citations and
four unresolved section/figure references. The four bibliography sources
already exist in your supplied bibliography. The main report .tex was not
supplied, so this package contains a corrected bibliography and replacements
to apply to the report; it is not a recompiled or edited copy of the report.

HOW TO APPLY

1. Replace the bibliography in your LaTeX project with references.bib from
   this folder. All 23 of your original citation keys are preserved. Keep any
   additional entries from your project that were not in the supplied file.
2. Apply the matching snippets in report_citation_fixes.tex. Do not include
   that entire file with an input command: it contains alternative snippets
   and label-placement instructions for different parts of the report.
3. Keep the existing ACM bibliography setup. It should contain one copy of:

   \bibliographystyle{ACM-Reference-Format}
   \bibliography{references}

   The filename must match. Do not load this bibliography alongside another
   file containing the same keys. Do not add a separate References heading
   or a second BibLaTeX setup to the existing ACM/BibTeX configuration.
4. Recompile the report. Overleaf automatically runs the necessary passes;
   if stale references remain after the edits, use Recompile from scratch.
   Locally, the usual sequence is LaTeX, BibTeX, LaTeX, LaTeX.
5. Confirm that no [?] citations or ?? section/figure references remain.
   Reference numbers may change when citations are added. Use cite/ref
   commands, not manually typed numbers.

FOUR UNRESOLVED CITATIONS: SECTION 5.2, PDF PAGE 3

Text anchor                              Correct citation key
latent-factor collaborative filtering    koren2009matrix
10,000 MovieLens users                   harper2015movielens
related to item-based filtering          sarwar2001itembased
top-N recommendation tasks               cremonesi2010performance

The PDF cannot reveal the exact keys used by the unresolved cite commands.
Because these sources render elsewhere in the PDF, a key mismatch or empty
citation is more likely than a globally broken bibliography setup. An older
workspace snippet uses sarwar2001item; the current supplied bibliography uses
sarwar2001itembased. Update the report to the latter if that old key occurs.
Do not add duplicate bibliographic entries under both names.

FOUR UNRESOLVED INTERNAL REFERENCES

- Page 3, Section 5.2: "Figure ??" should point to the model-comparison
  figure, currently Figure 3. The separate "Figure 3." line immediately
  below it appears stray and should be removed if present in the source.
- Page 4, Section 6: "As noted in Section ??" should point to Onboarding
  and User Feedback, currently Section 5.1.
- Page 7, Figure 4 caption: "early exploration in Figure ??" should point
  to the early onboarding screenshots, currently Figure 2.
- Page 2, Section 4.3: the sentence claims that logged recommendations and
  feedback underpin the evaluation. The supplied report describes a
  questionnaire and an offline MovieLens benchmark, without establishing
  that use of event logs. The proposed snippet removes the broken reference
  and describes those logs as supporting future evaluation. If logs really
  were used in a reported analysis, instead describe that analysis and point
  to its actual section.

The snippet file proposes descriptive labels. Existing valid labels can be
reused instead. Put section labels after the relevant heading and figure
labels immediately after the caption; define each label once.

BIBLIOGRAPHY CHANGES

The sources reviewed correspond to the supplied entries. No replacement
papers or duplicate aliases were added. The changes fill missing metadata:

- gomezuribe2015netflix: added numpages = {19}.
- iyengar2000choice: added DOI 10.1037/0022-3514.79.6.995.
- scheibehenne2010choice: added DOI 10.1086/651235.
- chernev2015choice: added DOI 10.1016/j.jcps.2014.08.002.
- linden2003amazon: added DOI 10.1109/MIC.2003.1167344.
- rashid2002getting: added DOI 10.1145/502716.502737.
- elahi2016survey: added DOI 10.1016/j.cosrev.2016.05.002.
- pommeranz2012designing: added issue number 4--5; its supplied DOI is correct.
- graus2015improving: added DOI 10.1145/2792838.2799681; pp. 273--276 are correct.
- nielsen1993usability: added book DOI 10.1016/C2009-0-21512-1.
- tmdb, supabase, swiftui: added lastaccessed = {November 27, 2026}.

ACM-Reference-Format uses lastaccessed for retrieval dates, rather than
urldate. Both are retained for portability. The pages have no established
publication year, so [n. d.] is appropriate; an access date is not a
publication date. Article numbers remain in ACM's articleno/numpages fields.

UNCITED ENTRIES AND CITATION SCOPE

The PDF prints 20 references; the supplied bibliography contains 23.
cormack2009rrf, schnabel2016recommendations and nielsen1993usability are not
cited in the supplied PDF. This is normal: BibTeX prints cited entries.
Keep them available, but do not force them into the reference list merely
to make the counts match. Optional relevant placements for the first two
are in the snippet file. Use the Cormack citation only if the reported blend
is an adaptation of reciprocal-rank fusion. Nielsen need not be cited.

Section 6's "Swiping is known to..." generalizes beyond the cited thesis.
The proposed wording attributes the result to Fink's comparison of four
onboarding methods for leisure-activity recommendations. That study does
not establish that swiping always produces less accurate movie preferences.

Table 3's caption also says "Appendix A. Model Breakdowns", while Appendix A
is headed "Final App". Align the appendix heading/caption and avoid a
hard-coded appendix identifier in the caption.

The research citations support algorithms, metrics and prior findings.
Your model's formula, filtering choices and measured scores remain your
own implementation and experimental results. The 2015 MovieLens paper is
the citation explicitly requested in the official MovieLens 32M README.

VERIFICATION AND LIMITS

The supplied PDF was extracted and its citation/reference pages visually
checked. Bibliography metadata was checked against publisher, author and
university records. All 23 keys were preserved, and the bibliography's
structure and replacement citation keys were checked. The full report has
not been recompiled because its .tex source and project assets were not
provided. The replacement labels must be inserted in that source.

Some publisher pages blocked direct retrieval. In those cases author-hosted
papers and institutional records were used. Iyengar's original paper and
PubMed use a legacy double slash after 10.1037; the supplied correction uses
the single-slash form also cited in APA-hosted publications.

SOURCES FOR CHANGED METADATA AND REFERENCE HANDLING

Netflix article:
https://doi.org/10.1145/2843948
Iyengar original paper:
https://homepages.se.edu/cvonbergen/files/2013/01/When-Choice-is-Demotivating_Can-One-Desire-Too-Much-of-a-Good-Thing.pdf
APA-hosted reference using the single-slash DOI:
https://www.apa.org/pubs/journals/releases/psp-102-2-264.pdf
Scheibehenne publisher record:
https://academic.oup.com/jcr/article-abstract/37/3/409/1827647
Chernev author paper:
https://chernev.com/wp-content/uploads/2017/02/ChoiceOverload_JCP_2015.pdf
Linden publisher record:
https://ieeexplore.ieee.org/document/1167344
Rashid author-group publication list:
https://cse-movie-teapot.cs.umn.edu/publications/
Elahi publisher record:
https://www.sciencedirect.com/science/article/pii/S1574013715300150
Pommeranz institutional record:
https://research.tudelft.nl/en/publications/designing-interfaces-for-explicit-preference-elicitation-a-user-c/
Graus institutional record:
https://research.tue.nl/en/publications/improving-the-user-experience-during-cold-start-through-choice-ba/
Nielsen publisher record:
https://www.sciencedirect.com/book/9780125184069/usability-engineering
Fink thesis and study scope:
https://repositum.tuwien.at/handle/20.500.12708/216555
MovieLens 32M citation instructions:
https://files.grouplens.org/datasets/movielens/ml-32m-README.html
Official software documentation:
https://developer.themoviedb.org/docs/getting-started
https://supabase.com/docs
https://developer.apple.com/swiftui/
ACM bibliography style (lastaccessed field and output.url):
https://raw.githubusercontent.com/borisveytsman/acmart/primary/ACM-Reference-Format.bst
Overleaf bibliography and compilation guidance:
https://www.overleaf.com/learn/latex/Bibliography_management_with_bibtex
