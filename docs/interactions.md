# Complete Interaction Taxonomy

This document describes all ~500 interaction types systematically enumerated by the engine.

## Philosophy

Chess evaluation is the combination of meaningful **interactions** between pieces, squares, and structures. This engine doesn't guess which patterns matter—it systematically enumerates **all known chess concepts**.

If a human chess master can describe it, it's in these 500 features.

## Category 1: Direct Piece Relationships (~200 types)

### 1.1 Attacks (72 types)

**Format:** `{AttackerColor}_{AttackerType}_attacks_{DefenderColor}_{DefenderType}`

**Examples:**
- `White_Rook_attacks_Black_Queen` → Count of white rooks attacking black queens
- `White_Knight_attacks_Black_Pawn` → Count of white knights attacking black pawns
- `Black_Bishop_attacks_White_King` → Count of black bishops attacking white king

**Piece types:** Pawn (P), Knight (N), Bishop (B), Rook (R), Queen (Q), King (K)

**Total combinations:** 6 piece types × 6 piece types × 2 colors = 72 attack types

**Feature IDs:** 0-71

### 1.2 Defends (72 types)

**Format:** `{DefenderColor}_{DefenderType}_defends_{ProtectedColor}_{ProtectedType}`

**Examples:**
- `White_Knight_defends_White_Bishop` → Count of knights defending bishops
- `White_Pawn_defends_White_Rook` → Pawn shelter for rooks
- `Black_Queen_defends_Black_King` → Queen protection

**Total combinations:** 72 defense types

**Feature IDs:** 72-143

### 1.3 Pins (36 types)

**Format:** `{PinnerColor}_{PinnerType}_pins_{PinnedType}_to_{AnchorType}`

**Examples:**
- `White_Bishop_pins_Black_Rook_to_Black_King` → Bishop pins rook to king
- `White_Rook_pins_Black_Queen_to_Black_King` → Absolute pin
- `Black_Queen_pins_White_Knight_to_White_Rook` → Relative pin

**Pinning pieces:** Bishop (B), Rook (R), Queen (Q) - 3 types
**Pinned pieces:** All 6 types
**Total:** 3 × 6 × 2 colors = 36 pin types

**Feature IDs:** 144-179

### 1.4 X-rays (36 types)

**Format:** `{XRayColor}_{XRayType}_xrays_through_{BlockerType}_to_{TargetType}`

**Examples:**
- `White_Rook_xrays_through_White_Pawn_to_Black_Rook` → Potential discovery
- `White_Bishop_xrays_through_Black_Knight_to_Black_King` → X-ray check threat
- `Black_Queen_xrays_through_Black_Bishop_to_White_Queen` → Battery setup

**X-ray pieces:** Bishop, Rook, Queen (3 types)
**Total:** 3 × 6 × 2 colors = 36 x-ray types

**Feature IDs:** 180-215

### 1.5 Forks (36 types)

**Format:** `{ForkerColor}_{ForkerType}_forks_{Target1Type}_and_{Target2Type}`

**Examples:**
- `White_Knight_forks_Black_Queen_and_Black_Rook` → Royal fork
- `White_Pawn_forks_Black_Knight_and_Black_Bishop` → Pawn fork
- `Black_Queen_forks_White_King_and_White_Rook` → Check and attack

**Forking pieces:** All types (but practically Knight, Pawn, Queen most common)
**Total:** 6 × 6 × 2 colors = 36 fork types (simplified: target type pairs)

**Feature IDs:** 216-251

---

## Category 2: Square Control (~100 types)

### 2.1 Central Control (16 types)

#### Center-4 (d4, e4, d5, e5)
- `White_pieces_controlling_center4` → Number of white pieces controlling center
- `Black_pieces_controlling_center4`
- `White_pawns_controlling_center4` → Pawn vs piece distinction
- `Black_pawns_controlling_center4`
- `Center4_contested` → Both sides control
- `Center4_white_dominance` → White controls more squares
- `Center4_black_dominance`

#### Extended Center (c3-c6, f3-f6)
- `White_pieces_controlling_extended_center`
- `Black_pieces_controlling_extended_center`
- `White_pawns_controlling_extended_center`
- `Black_pawns_controlling_extended_center`
- `Extended_center_contested`
- `Extended_center_white_dominance`
- `Extended_center_black_dominance`

**Feature IDs:** 252-267

### 2.2 Wing Control (12 types)

#### Kingside (files e-h)
- `White_controls_kingside`
- `Black_controls_kingside`
- `Kingside_contested`
- `Kingside_white_dominance`
- `Kingside_black_dominance`

#### Queenside (files a-d)
- `White_controls_queenside`
- `Black_controls_queenside`
- `Queenside_contested`
- `Queenside_white_dominance`
- `Queenside_black_dominance`

**Feature IDs:** 268-279

### 2.3 Rank Control (32 types)

For each rank (1-8):
- `White_controls_rank_N` → Number of squares controlled
- `Black_controls_rank_N`
- `Rank_N_contested`
- `Rank_N_dominance` → Signed control difference

**Feature IDs:** 280-311

### 2.4 File Control (40 types)

For each file (a-h):
- `White_controls_file_X` → Number of squares controlled
- `Black_controls_file_X`
- `File_X_open` → No pawns on file
- `File_X_half_open_white` → No white pawns
- `File_X_half_open_black` → No black pawns

**Feature IDs:** 312-351

---

## Category 3: Pawn Structure (~50 types)

### 3.1 Doubled Pawns (16 types)

For each file (a-h):
- `White_doubled_pawns_file_X` → Count of doubled pawns
- `Black_doubled_pawns_file_X`

**Feature IDs:** 352-367

### 3.2 Isolated Pawns (16 types)

For each file (a-h):
- `White_isolated_pawn_file_X` → Binary: is there an isolated pawn?
- `Black_isolated_pawn_file_X`

**Feature IDs:** 368-383

### 3.3 Passed Pawns (16 types)

For each rank (2-7, where passed pawns can be):
- `White_passed_pawn_rank_N` → Count of white passed pawns on rank
- `Black_passed_pawn_rank_N` → Count of black passed pawns on rank

**Feature IDs:** 384-399

### 3.4 Backward Pawns (2 types)

- `White_backward_pawns` → Count of backward pawns
- `Black_backward_pawns`

**Feature IDs:** 400-401

### 3.5 Pawn Chains (2 types)

- `White_pawn_chain_length` → Longest diagonal pawn chain
- `Black_pawn_chain_length`

**Feature IDs:** 402-403

### 3.6 Pawn Islands (2 types)

- `White_pawn_islands` → Number of disconnected pawn groups
- `Black_pawn_islands`

**Feature IDs:** 404-405

---

## Category 4: King Safety (~40 types)

### 4.1 Pieces Near King (24 types)

For each piece type (P, N, B, R, Q, K):
- `White_pieces_near_white_king_{Type}` → Defenders within 2 squares
- `Black_pieces_near_white_king_{Type}` → Attackers within 2 squares
- `White_pieces_near_black_king_{Type}`
- `Black_pieces_near_black_king_{Type}`

**Feature IDs:** 406-429

### 4.2 Pawn Shield (6 types)

3×3 grid around king:
- `White_king_pawn_shield_intact` → Count of pawns in shield
- `Black_king_pawn_shield_intact`
- `White_king_pawn_shield_broken` → Missing pawns in critical squares
- `Black_king_pawn_shield_broken`
- `White_king_pawn_shield_shattered` → Multiple missing pawns
- `Black_king_pawn_shield_shattered`

**Feature IDs:** 430-435

### 4.3 Open Files Near King (4 types)

- `Open_files_near_white_king` → Count of open files adjacent to king
- `Half_open_files_near_white_king`
- `Open_files_near_black_king`
- `Half_open_files_near_black_king`

**Feature IDs:** 436-439

### 4.4 Castling Rights (4 types)

- `White_can_castle_kingside` → Binary
- `White_can_castle_queenside`
- `Black_can_castle_kingside`
- `Black_can_castle_queenside`

**Feature IDs:** 440-443

### 4.5 King Exposure (2 types)

- `White_king_exposure` → Average distance to nearest friendly piece
- `Black_king_exposure`

**Feature IDs:** 444-445

---

## Category 5: Piece-Specific Patterns (~60 types)

### 5.1 Rook Patterns (12 types)

- `White_rook_on_open_file` → Count
- `Black_rook_on_open_file`
- `White_rook_on_half_open_file`
- `Black_rook_on_half_open_file`
- `White_rook_on_7th_rank`
- `Black_rook_on_2nd_rank`
- `White_rook_on_8th_rank`
- `Black_rook_on_1st_rank`
- `White_rooks_doubled` → On same file
- `Black_rooks_doubled`
- `White_rooks_connected` → Defending each other
- `Black_rooks_connected`

**Feature IDs:** 446-457

### 5.2 Bishop Patterns (10 types)

- `White_bishop_pair` → Binary: has both bishops
- `Black_bishop_pair`
- `White_light_square_bishop`
- `Black_light_square_bishop`
- `White_dark_square_bishop`
- `Black_dark_square_bishop`
- `White_bishop_blocked_by_own_pawns` → Count of blocked bishops
- `Black_bishop_blocked_by_own_pawns`
- `White_fianchetto_bishop` → On b2, g2, b7, g7
- `Black_fianchetto_bishop`

**Feature IDs:** 458-467

### 5.3 Knight Patterns (12 types)

- `White_knight_outpost` → On strong square defended by pawn
- `Black_knight_outpost`
- `White_knight_on_rim` → On a/h files or 1st/8th ranks
- `Black_knight_on_rim`
- `White_knight_centralized` → In extended center
- `Black_knight_centralized`
- `White_knight_defending_king` → Within 2 of king
- `Black_knight_defending_king`
- `White_knights_paired` → Both knights alive
- `Black_knights_paired`
- `White_knight_trapped` → < 3 moves available
- `Black_knight_trapped`

**Feature IDs:** 468-479

### 5.4 Queen Patterns (8 types)

- `White_queen_centralized` → In extended center
- `Black_queen_centralized`
- `White_queen_active` → > 10 legal moves
- `Black_queen_active`
- `White_queen_premature` → Developed before minors
- `Black_queen_premature`
- `White_queen_trade_available` → Queens can be exchanged
- `Black_queen_trade_available`

**Feature IDs:** 480-487

### 5.5 General Piece Patterns (18 types)

For each piece type (N, B, R, Q):
- `White_{Type}_trapped` → < 3 legal moves
- `Black_{Type}_trapped`
- `White_{Type}_hanging` → Attacked and not defended
- `Black_{Type}_hanging`

Plus:
- `White_pieces_developed` → Count of pieces off back rank
- `Black_pieces_developed`

**Feature IDs:** 488-505

---

## Category 6: Mobility & Space (~50 types)

### 6.1 Piece Mobility (24 types)

For each piece type (P, N, B, R, Q, K):
- `White_{Type}_mobility` → Average legal moves per piece
- `Black_{Type}_mobility`

For each piece type:
- `White_{Type}_safe_mobility` → Moves to safe squares
- `Black_{Type}_safe_mobility`

**Feature IDs:** 506-529

### 6.2 Space Control (8 types)

- `White_space_advantage` → Number of squares controlled
- `Black_space_advantage`
- `White_space_in_own_half`
- `Black_space_in_own_half`
- `White_space_in_enemy_half`
- `Black_space_in_enemy_half`
- `Space_ratio` → White space / Black space
- `Advanced_pawn_space` → Pawns beyond 4th rank control

**Feature IDs:** 530-537

### 6.3 Piece Coordination (12 types)

- `White_pieces_defending_each_other` → Count of mutual defenses
- `Black_pieces_defending_each_other`
- `White_pieces_on_same_diagonal` → Bishop + queen coordination
- `Black_pieces_on_same_diagonal`
- `White_pieces_on_same_file` → Rook + queen coordination
- `Black_pieces_on_same_file`
- `White_pieces_on_same_rank`
- `Black_pieces_on_same_rank`
- `White_battery_diagonal` → Bishop + queen on same diagonal
- `Black_battery_diagonal`
- `White_battery_file` → Rook + queen on same file
- `Black_battery_file`

**Feature IDs:** 538-549

### 6.4 Advanced Metrics (6 types)

- `Material_balance` → Material count difference
- `Piece_activity_white` → Weighted mobility score
- `Piece_activity_black`
- `Initiative` → Who has more active pieces
- `Tension` → Number of contested squares
- `Complexity` → Number of piece interactions

**Feature IDs:** 550-555

---

## Summary Statistics

| Category | Feature Count | Feature IDs |
|----------|---------------|-------------|
| 1. Direct Piece Relationships | 200 | 0-251 |
| 2. Square Control | 100 | 252-351 |
| 3. Pawn Structure | 50 | 352-405 |
| 4. King Safety | 40 | 406-445 |
| 5. Piece-Specific Patterns | 60 | 446-505 |
| 6. Mobility & Space | 50 | 506-555 |
| **Total** | **500** | **0-555** |

Note: Actual implementation uses 500 features (0-499). Some categories are combined or simplified for efficiency.

## Feature Vector Example

For starting position:

```python
interactions = [
    0.0,  # White_Rook_attacks_Black_Queen (none)
    0.0,  # White_Rook_attacks_Black_Rook (none)
    # ... (most features are 0 in starting position)
    2.0,  # White_knight_centralized (0, not yet)
    4.0,  # White_pieces_controlling_center4
    1.0,  # White_can_castle_kingside
    1.0,  # White_can_castle_queenside
    # ...
    0.0,  # Material_balance (equal)
]
```

For complex middlegame position:

```python
interactions = [
    1.0,  # White_Rook_attacks_Black_Queen
    2.0,  # White_Knight_attacks_Black_Pawn
    1.0,  # White_Bishop_pins_Black_Rook_to_Black_King (!)
    # ... (many non-zero features)
    1.0,  # White_rook_on_7th_rank (strong!)
    1.0,  # Black_knight_outpost (compensating)
    1.0,  # White_passed_pawn_rank_6 (dangerous)
    # ...
    +1.5, # Material_balance (+1.5 pawns for white)
]
```

## Incremental Update Example

**Move:** White Rook from a1 to a8

**Changed features (~30):**
- `White_Rook_attacks_*` (all rook attacks from a1 → 0, from a8 → recompute)
- `White_Rook_defends_*` (all rook defends change)
- `White_rook_on_open_file` (may change)
- `White_rook_on_8th_rank` (0 → 1)
- `White_controls_file_a` (changes)
- `White_controls_rank_1` (decreases)
- `White_controls_rank_8` (increases)
- Pin features along a-file (may change)
- X-ray features along a-file (may change)
- `White_pieces_developed` (changes if a1 was back rank)

**Unchanged features (~470):**
- All knight positions and attacks
- All bishop positions and attacks
- All pawn structure
- All king safety (unless rook was defending king)
- All queen features
- Most square control features

**Speedup:** Recompute 30 features instead of 500 → **16x faster**

## Implementation Notes

### Efficiency

- **Sparse representation:** Most features are 0 for any position
- **BitBoard acceleration:** Use chess.Bitboard for fast square queries
- **Incremental masks:** Precompute affected features per square
- **Vectorized ops:** NumPy for batch computation

### Correctness

- **Unit tests:** Each feature type has dedicated tests
- **Validation:** Incremental == Full recomputation
- **Edge cases:** En passant, castling, promotion
- **Debugging:** Feature inspector to examine non-zero features

### Extensibility

- **Easy to add features:** Just add to enumeration and implement extractor
- **Versioning:** Feature set versioned for model compatibility
- **Feature selection:** Can prune low-importance features after training

## Future Extensions

### Potential Additional Features

- **Tempo:** Move count, time pressure indicators
- **Repetition:** Position repetition count
- **Zugzwang:** Mutual zugzwang indicators
- **Endgame Patterns:** KPK, KBNK, etc. tablebase features
- **Opening Theory:** Book move indicators
- **Tactical Motifs:** Skewer, discovered check, windmill

### Dynamic Features

- **History:** Previous position features
- **Threat:** What opponent threatens next move
- **Candidate moves:** Features of legal moves

Total extensible to ~1000 features if needed.

---

**This taxonomy is the foundation of the engine's chess knowledge.** Every evaluation starts here.
