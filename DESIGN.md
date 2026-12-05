# Design System: The Lodge Photo Club (Counter)

## Aesthetic Direction
Editorial print-meets-field-counter workspace for **The Lodge Maribaya Photo Club**. Inspired by vintage national park photo club ephemera and architectural print grids: warm cream paper surfaces, deep pine structural frames (`2px solid #0F4D39`), crisp `0px` corners, and vibrant moss highlights (`#CFDF91`) reserved for key focal markers (`on replay.`, `moments.`, threshold readout, and guide opener).

## Visual Dials
- **ENERGY**: 2 (calm editorial counter utility with deliberate moss focal accents)
- **RHYTHM**: 2 (structured 2-column architectural grid with inset tinted field blocks)
- **MOTION**: 1 (restraint-first: crisp hover/focus states, subtle shutter flash, `prefers-reduced-motion` respected)

## Color Palette (WCAG AA Verified)
| Token | Hex | Role | Contrast Check |
| --- | --- | --- | --- |
| `--cream` | `#EBE9DD` | Outer page canvas & top navigation bar | `#0F4D39` text: `8.05:1` PASS |
| `--paper` | `#F7F5ED` | Primary panel surface, inputs, photo tiles | `#0F4D39` text: `8.99:1` PASS |
| `--visitor-bg` | `#EEEFE5` | Inset blocks (visitor card, dropzone, threshold, Samba bar) | `#0F4D39` text: `8.46:1` PASS |
| `--green` | `#0F4D39` | Primary ink, `2px` panel frames, `1px` borders, primary CTA fill | `#F7F5ED` text: `8.99:1` PASS |
| `--moss` | `#CFDF91` | Editorial highlight accent (badges, threshold output, stamp, guide opener) | `#0F4D39` text: `6.83:1` PASS |
| `--mint` | `#4BA589` | Live status dot, heading period accent, active selection ring | Accent/non-text UI |
| `--line` | `#AAB7A4` | Hairline structural dividers & secondary frames | Structural divider |
| `--muted` | `#50685B` | Secondary helper copy, captions, placeholders | `#F7F5ED`: `5.54:1` / `#EBE9DD`: `4.96:1` PASS |
| `--error` | `#A13A29` | Required markers & inline validation alerts | `#EEEFE5`: `5.75:1` PASS |

## Typography
- **Primary UI & Display**: `Basis Grotesque Arabic Pro` loaded locally from `/static/fonts/BasisGrotesqueArabicPro-*.ttf` (`300`, `400`, `500`, `700`, `900`), with `tabular-nums` for photo counters, similarity percentages, and dwell time.
- **Editorial Accent Serif**: `Georgia, serif` italic, restricted strictly to the two focal accents (`on replay.` badge and `moments.` hero span) to match the reference identity.

## Layout & Component Rules
1. **Zero-Radius Editorial Framing**: `border-radius: 0` across panels, inputs, buttons, tabs, and photo tiles; `2px solid #0F4D39` for outer workspace panels and modals; `1px solid #0F4D39` for interactive controls.
2. **Asymmetric 2-Column Workspace**: `grid-template-columns: minmax(400px, 0.83fr) minmax(0, 1.17fr)` at desktop (`max-width: 1450px`), collapsing cleanly to 1 column at `<= 760px` with zero horizontal overflow down to `375px`.
3. **Touch & Keyboard Ergonomics**: All primary buttons, tabs, and inputs maintain `min-height >= 40px` (`>= 44px` on primary submit and mobile tap targets), paired with a high-visibility `3px solid #B47B37` `focus-visible` ring.

## Deliberate Design Choices (R-31)
- **Tilted Moss Accents (`-3deg`, `-7deg`, `10deg`)**: Intentional editorial stamp geometry taken directly from the Maribaya Photo Club reference (`on replay.`, `moments.`, upload sticker, and `KEEP THE GOOD DAYS.` circular stamp) to give the counter warmth without cluttering data fields.
- **Sharp `0px` Corners on All Controls**: Reinforces the print-poster and darkroom contact-sheet character of the reference while distinguishing the counter from generic rounded SaaS dashboards.
- **Local Brand Collage in Empty State**: Displays The Lodge Maribaya forest imagery (`/static/img/maribaya-main.jpg`, `/static/img/maribaya-sub.jpg`, `/static/img/maribaya-wave.png`) inside the standby gallery panel so the counter screen stays inviting between guest searches.
