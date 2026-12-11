//! Brute-force search for rook and bishop magic bitboard multipliers.
//!
//! Generates sparse 64-bit candidates per square, checks that the top byte of
//! `mask * magic` has enough bits set, and verifies that every blocker subset
//! hashes without a destructive collision. Prints ready-to-paste Rust arrays
//! for `src/magic_numbers.rs`.
//!
//! ```text
//! cargo run --release --example find_magics > magics.txt
//! ```

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const MIN_HIGH_PRODUCT_BITS: u32 = 6;

fn on_board(file_index: i8, rank_index: i8) -> bool {
    (0..8).contains(&file_index) && (0..8).contains(&rank_index)
}

/// Ray-walk reference attacks used to verify candidate multipliers.
fn ray_attacks(square: usize, occupancy: u64, directions: &[(i8, i8)]) -> u64 {
    let mut attacks = 0u64;
    for &(file_delta, rank_delta) in directions {
        let mut file = (square % 8) as i8 + file_delta;
        let mut rank = (square / 8) as i8 + rank_delta;
        while on_board(file, rank) {
            let bit = 1u64 << (rank * 8 + file);
            attacks |= bit;
            if occupancy & bit != 0 {
                break;
            }
            file += file_delta;
            rank += rank_delta;
        }
    }
    attacks
}

/// Relevant blocker mask for `square`, omitting board edge squares.
fn slider_mask(square: usize, directions: &[(i8, i8)]) -> u64 {
    let mut mask = 0u64;
    for &(file_delta, rank_delta) in directions {
        let mut file = (square % 8) as i8 + file_delta;
        let mut rank = (square / 8) as i8 + rank_delta;
        while on_board(file, rank) && on_board(file + file_delta, rank + rank_delta) {
            mask |= 1u64 << (rank * 8 + file);
            file += file_delta;
            rank += rank_delta;
        }
    }
    mask
}

/// Software bit-deposit (`pdep`) to enumerate every subset of `mask`.
fn pdep(mut source: u64, mut mask: u64) -> u64 {
    let mut deposited = 0u64;
    while mask != 0 {
        let lowest = mask & mask.wrapping_neg();
        if source & 1 != 0 {
            deposited |= lowest;
        }
        source >>= 1;
        mask &= mask - 1;
    }
    deposited
}

/// XorShift64* stream for producing candidate multipliers.
struct MagicRng(u64);

impl MagicRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn sparse_candidate(&mut self) -> u64 {
        // Combining three draws biases candidates toward sparse multipliers.
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}

fn find_magic(square: usize, directions: &[(i8, i8)], rng: &mut MagicRng) -> u64 {
    let blocker_mask = slider_mask(square, directions);
    let blocker_bits = blocker_mask.count_ones();
    let subset_count = 1usize << blocker_bits;
    let occupancies: Vec<u64> = (0..subset_count)
        .map(|subset| pdep(subset as u64, blocker_mask))
        .collect();
    let reference_attacks: Vec<u64> = occupancies
        .iter()
        .map(|&occupancy| ray_attacks(square, occupancy, directions))
        .collect();
    // Generation stamps avoid clearing the lookup table for every candidate.
    let mut used_slots = vec![(0u32, 0u64); subset_count];
    let mut generation = 0u32;

    loop {
        let magic = rng.sparse_candidate();
        // Reject sparse high product bytes before checking every occupancy.
        if (blocker_mask.wrapping_mul(magic) >> 56).count_ones() < MIN_HIGH_PRODUCT_BITS {
            continue;
        }
        generation += 1;
        let mut collision_free = true;
        for (&occupancy, &reference_attack) in occupancies.iter().zip(&reference_attacks) {
            let index = (occupancy.wrapping_mul(magic) >> (64 - blocker_bits)) as usize;
            let (slot_generation, attacks) = used_slots[index];
            if slot_generation != generation {
                used_slots[index] = (generation, reference_attack);
            } else if attacks != reference_attack {
                collision_free = false;
                break;
            }
        }
        if collision_free {
            return magic;
        }
    }
}

fn print_table(table_name: &str, multipliers: &[u64]) {
    println!("pub const {table_name}: [u64; 64] = [");
    for row in multipliers.chunks(2) {
        let formatted: Vec<String> = row
            .iter()
            .map(|multiplier| format!("0x{multiplier:016X}"))
            .collect();
        println!("    {},", formatted.join(", "));
    }
    println!("];");
}

fn main() {
    let mut rng = MagicRng(0x9E37_79B9_7F4A_7C15);
    let rook_multipliers: Vec<u64> = (0..64)
        .map(|square| find_magic(square, &ROOK_DIRS, &mut rng))
        .collect();
    let bishop_multipliers: Vec<u64> = (0..64)
        .map(|square| find_magic(square, &BISHOP_DIRS, &mut rng))
        .collect();

    print_table("ROOK_MAGICS", &rook_multipliers);
    println!();
    print_table("BISHOP_MAGICS", &bishop_multipliers);
}
