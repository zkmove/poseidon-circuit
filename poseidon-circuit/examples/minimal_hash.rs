//! Minimal 2-to-1 Poseidon hash circuit using the `poseidon::hash2` gadget
//! and `Pow5Chip`, bypassing `SpongeChip` and the hash-table glue.
//!
//! `state = [0, a, b] -> permute -> state[0]` is exactly what the sponge does
//! for a fixed 2-field message with domain 0, so this is semantically the same
//! hash with far fewer columns.
//!
//! Run:
//! ```text
//! cargo run -p poseidon-circuit --example minimal_hash
//! ```

use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, G1Affine},
    plonk::{
        create_proof, keygen_pk, keygen_vk, Advice, Circuit, Column, ConstraintSystem,
        ErrorFront as Error, Instance,
    },
    poly::kzg::commitment::{KZGCommitmentScheme, ParamsKZG},
    poly::kzg::multiopen::ProverSHPLONK,
    transcript::{Blake2bWrite, Challenge255, TranscriptWriterBuffer},
};
use poseidon_circuit::{
    poseidon::{hash2, PermuteChip, Pow5Chip, Pow5Config},
    Bn256Fr as Fr, Hashable,
};
use rand::SeedableRng;
use rand_xorshift::XorShiftRng;

type Pow5 = Pow5Chip<Fr, 3, 2>;
type Spec = <Fr as Hashable>::SpecType;
type ChipConfig = Pow5Config<Fr, 3, 2>;

#[derive(Clone, Debug)]
struct MinimalHash {
    a: Value<Fr>,
    b: Value<Fr>,
}

impl Circuit<Fr> for MinimalHash {
    /// (Pow5 config, witness I/O column, public-input column)
    type Config = (ChipConfig, Column<Advice>, Column<Instance>);
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            a: Value::unknown(),
            b: Value::unknown(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        // Permutation chip (4 advice, 6 fixed + 4 selectors) + I/O + constants.
        let chip = <Pow5 as PermuteChip<Fr, Spec, 3, 2>>::configure(meta);
        let io = meta.advice_column();
        let instance = meta.instance_column();
        meta.enable_equality(io);
        meta.enable_equality(instance);
        // `hash2` binds the capacity (domain) cell to a constant.
        let constants = meta.fixed_column();
        meta.enable_constant(constants);
        (chip, io, instance)
    }

    fn synthesize(
        &self,
        (chip_config, io, instance): Self::Config,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), Error> {
        let chip = <Pow5 as PermuteChip<Fr, Spec, 3, 2>>::construct(chip_config);

        let (a, b) = layouter.assign_region(
            || "io",
            |mut region| {
                let a = region.assign_advice(|| "a", io, 0, || self.a)?;
                let b = region.assign_advice(|| "b", io, 1, || self.b)?;
                Ok((a, b))
            },
        )?;

        // Domain 0 = MPT / plain Poseidon(a, b).
        let digest =
            hash2::<Fr, Spec, _>(&chip, &mut layouter, io, a.clone(), b.clone(), Fr::ZERO)?;

        // Public inputs: a, b, digest = state[0].
        layouter.constrain_instance(a.cell(), instance, 0)?;
        layouter.constrain_instance(b.cell(), instance, 1)?;
        layouter.constrain_instance(digest.cell(), instance, 2)?;
        Ok(())
    }
}

fn main() {
    let a = Fr::from(1u64);
    let b = Fr::from(2u64);
    let hash = Fr::hash_with_domain([a, b], Fr::zero());
    let instances = vec![a, b, hash];

    let circuit = MinimalHash {
        a: Value::known(a),
        b: Value::known(b),
    };

    let mut cs = ConstraintSystem::<Fr>::default();
    let _ = MinimalHash::configure(&mut cs);
    println!(
        "columns: advice={} fixed={} instance={} selectors={}",
        cs.num_advice_columns(),
        cs.num_fixed_columns(),
        cs.num_instance_columns(),
        cs.num_selectors(),
    );

    let k = 6;
    let prover = MockProver::run(k, &circuit, vec![instances.clone()]).unwrap();
    prover.assert_satisfied();
    println!("MockProver: satisfied");

    let mut rng = XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x5d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ]);
    let params = ParamsKZG::<Bn256>::setup(k, &mut rng);
    let vk = keygen_vk(&params, &circuit).expect("keygen_vk");
    let pk = keygen_pk(&params, vk, &circuit).expect("keygen_pk");
    let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<_>>::init(vec![]);
    create_proof::<
        KZGCommitmentScheme<Bn256>,
        ProverSHPLONK<Bn256>,
        Challenge255<G1Affine>,
        XorShiftRng,
        Blake2bWrite<Vec<u8>, G1Affine, Challenge255<G1Affine>>,
        MinimalHash,
    >(
        &params,
        &pk,
        &[circuit],
        &[vec![instances]],
        rng,
        &mut transcript,
    )
    .expect("create_proof");
    println!("proof size: {} bytes", transcript.finalize().len());
}
