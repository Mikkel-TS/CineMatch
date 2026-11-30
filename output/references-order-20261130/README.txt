CineMatch: references numbered in order of first appearance

1. Upload ACM-Reference-Format-citation-order.bst to the same Overleaf project/folder as the main .tex file.
2. Replace the existing bibliography-style line with:
   \bibliographystyle{ACM-Reference-Format-citation-order}
3. Keep the existing \bibliography{references} line (or your actual .bib filename).
4. Recompile from scratch so the bibliography and in-text citations are regenerated.

Keep the pasted .bib file and existing \cite{...} commands. Reordering .bib entries is not what controls the numbering.
New sources receive 1, 2, 3, ... in the order they are first cited; later citations of the same source retain its number.
The current report cites 20 of the 23 supplied entries. Cormack, Schnabel, and Nielsen are unused and do not appear unless cited or forced with \nocite.

Expected first references: 1 Gomez-Uribe & Hunt, 2 Iyengar & Lepper, 3 Bollen et al., 4 Scheibehenne et al., 5 Chernev et al.
Linden and Sarwar first occur in the same citation: their relative numbering follows the order of keys inside that \cite command.

This is a custom citation-order variant of the public-domain ACM style; its field-formatting functions are unchanged. The original paper PDF has not been rebuilt because the full .tex source was not supplied.

Expected numbering based on the visible order in the supplied PDF:
New   Old   Source
  1     7   Gomez-Uribe and Hunt
  2    10   Iyengar and Lepper
  3     2   Bollen et al.
  4    18   Scheibehenne et al.
  5     3   Chernev et al.
  6    14   Linden et al.
  7    17   Sarwar et al.
  8    13   Koren, Bell and Volinsky
  9     4   Cremonesi et al.
 10     9   Harper and Konstan
 11    16   Rashid et al.
 12     5   Elahi et al.
 13    15   Pommeranz et al.
 14     8   Graus and Willemsen
 15     6   Fink
 16    20   TMDB
 17    19   Supabase
 18     1   Apple / SwiftUI
 19    11   Jarvelin and Kekalainen
 20    12   Koren / Temporal Dynamics

Entries 6 and 7 may swap if their shared citation lists Sarwar before Linden; both are introduced at the same point.

Validation: compiled a sample using all 20 cited entries. Confirmed the bibliography key order, citations [1] through [20], and a repeated first citation remaining [1].
