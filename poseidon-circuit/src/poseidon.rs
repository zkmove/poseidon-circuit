//! The Poseidon algebraic hash function.

use std::convert::TryInto;
use std::fmt;
use std::marker::PhantomData;

use ff::{Field, FromUniformBytes};
use halo2_proofs::{
    circuit::{AssignedCell, Chip, Layouter},
    plonk::{Advice, Column, ConstraintSystem, ErrorFront as Error},
};

use poseidon_base::primitives::{
    Absorbing, ConstantLength, Domain, Spec, SpongeMode, Squeezing, State,
};

mod pow5;
pub use pow5::{Pow5Chip, Pow5Config, StateWord, Var};

mod septidon;
pub use poseidon_base::params::CachedConstants;
pub use septidon::SeptidonChip;

use std::fmt::Debug as DebugT;

/// A word from the padded input to a Poseidon sponge.
#[derive(Clone, Debug)]
pub enum PaddedWord<F: Field> {
    /// A message word provided by the prover.
    Message(AssignedCell<F, F>),
    /// A padding word, that will be fixed in the circuit parameters.
    Padding(F),
}

/// This trait is the interface to chips that implement a permutation.
pub trait PermuteChip<
    F: FromUniformBytes<64> + Ord,
    S: Spec<F, T, RATE>,
    const T: usize,
    const RATE: usize,
>: Chip<F> + Clone + DebugT + PoseidonInstructions<F, S, T, RATE>
{
    /// Configure the permutation chip.
    fn configure(meta: &mut ConstraintSystem<F>) -> Self::Config;

    /// Get a chip from its config.
    fn construct(config: Self::Config) -> Self;
}

/// The set of circuit instructions required to use the Poseidon permutation.
pub trait PoseidonInstructions<
    F: FromUniformBytes<64> + Ord,
    S: Spec<F, T, RATE>,
    const T: usize,
    const RATE: usize,
>: Chip<F>
{
    /// Variable representing the word over which the Poseidon permutation operates.
    type Word: Clone
        + fmt::Debug
        + From<AssignedCell<F, F>>
        + Into<AssignedCell<F, F>>
        + Send
        + Sync;

    /// Applies the Poseidon permutation to the given state.
    fn permute(
        &self,
        layouter: &mut impl Layouter<F>,
        initial_states: &State<Self::Word, T>,
    ) -> Result<State<Self::Word, T>, Error>;

    /// Applies the Poseidon permutation to the given states.
    fn permute_batch(
        &self,
        layouter: &mut impl Layouter<F>,
        initial_states: &[State<Self::Word, T>],
    ) -> Result<Vec<State<Self::Word, T>>, Error> {
        initial_states
            .iter()
            .map(|initial_state| self.permute(layouter, initial_state))
            .collect::<Result<Vec<_>, Error>>()
    }
}

/// The set of circuit instructions required to use the [`Sponge`] and [`Hash`] gadgets.
///
/// [`Hash`]: self::Hash
pub trait PoseidonSpongeInstructions<
    F: FromUniformBytes<64> + Ord,
    S: Spec<F, T, RATE>,
    D: Domain<F, RATE>,
    const T: usize,
    const RATE: usize,
>: PoseidonInstructions<F, S, T, RATE>
{
    /// Returns the initial empty state for the given domain.
    fn initial_state(&self, layouter: &mut impl Layouter<F>)
        -> Result<State<Self::Word, T>, Error>;

    /// Adds the given input to the state.
    fn add_input(
        &self,
        layouter: &mut impl Layouter<F>,
        initial_state: &State<Self::Word, T>,
        input: &Absorbing<PaddedWord<F>, RATE>,
    ) -> Result<State<Self::Word, T>, Error>;

    /// Extracts sponge output from the given state.
    fn get_output(state: &State<Self::Word, T>) -> Squeezing<Self::Word, RATE>;
}

/// A word over which the Poseidon permutation operates.
#[derive(Debug)]
pub struct Word<
    F: FromUniformBytes<64> + Ord,
    PoseidonChip: PoseidonInstructions<F, S, T, RATE>,
    S: Spec<F, T, RATE>,
    const T: usize,
    const RATE: usize,
> {
    inner: PoseidonChip::Word,
}

impl<
        F: FromUniformBytes<64> + Ord,
        PoseidonChip: PoseidonInstructions<F, S, T, RATE>,
        S: Spec<F, T, RATE>,
        const T: usize,
        const RATE: usize,
    > Word<F, PoseidonChip, S, T, RATE>
{
    /// The word contained in this gadget.
    pub fn inner(&self) -> PoseidonChip::Word {
        self.inner.clone()
    }

    /// Construct a [`Word`] gadget from the inner word.
    pub fn from_inner(inner: PoseidonChip::Word) -> Self {
        Self { inner }
    }
}

fn poseidon_sponge<
    F: FromUniformBytes<64> + Ord,
    PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
    S: Spec<F, T, RATE>,
    D: Domain<F, RATE>,
    const T: usize,
    const RATE: usize,
>(
    chip: &PoseidonChip,
    mut layouter: impl Layouter<F>,
    state: &mut State<PoseidonChip::Word, T>,
    input: Option<&Absorbing<PaddedWord<F>, RATE>>,
) -> Result<Squeezing<PoseidonChip::Word, RATE>, Error> {
    if let Some(input) = input {
        *state = chip.add_input(&mut layouter, state, input)?;
    }
    *state = chip.permute(&mut layouter, state)?;
    Ok(PoseidonChip::get_output(state))
}

/// A Poseidon sponge.
#[derive(Debug)]
pub struct Sponge<
    F: FromUniformBytes<64> + Ord,
    PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
    S: Spec<F, T, RATE>,
    M: SpongeMode,
    D: Domain<F, RATE>,
    const T: usize,
    const RATE: usize,
> {
    chip: PoseidonChip,
    mode: M,
    state: State<PoseidonChip::Word, T>,
    _marker: PhantomData<D>,
}

impl<
        F: FromUniformBytes<64> + Ord,
        PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
        S: Spec<F, T, RATE>,
        D: Domain<F, RATE>,
        const T: usize,
        const RATE: usize,
    > Sponge<F, PoseidonChip, S, Absorbing<PaddedWord<F>, RATE>, D, T, RATE>
{
    /// Constructs a new duplex sponge for the given Poseidon specification.
    pub fn new(chip: PoseidonChip, mut layouter: impl Layouter<F>) -> Result<Self, Error> {
        chip.initial_state(&mut layouter).map(|state| Sponge {
            chip,
            mode: Absorbing(
                (0..RATE)
                    .map(|_| None)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap(),
            ),
            state,
            _marker: PhantomData::default(),
        })
    }

    /// Absorbs an element into the sponge.
    pub fn absorb(
        &mut self,
        mut layouter: impl Layouter<F>,
        value: PaddedWord<F>,
    ) -> Result<(), Error> {
        for entry in self.mode.0.iter_mut() {
            if entry.is_none() {
                *entry = Some(value);
                return Ok(());
            }
        }

        // We've already absorbed as many elements as we can
        let _ = poseidon_sponge(
            &self.chip,
            layouter.namespace(|| "PoseidonSponge"),
            &mut self.state,
            Some(&self.mode),
        )?;
        self.mode = Absorbing::init_with(value);

        Ok(())
    }

    /// Transitions the sponge into its squeezing state.
    #[allow(clippy::type_complexity)]
    pub fn finish_absorbing(
        mut self,
        mut layouter: impl Layouter<F>,
    ) -> Result<Sponge<F, PoseidonChip, S, Squeezing<PoseidonChip::Word, RATE>, D, T, RATE>, Error>
    {
        let mode = poseidon_sponge(
            &self.chip,
            layouter.namespace(|| "PoseidonSponge"),
            &mut self.state,
            Some(&self.mode),
        )?;

        Ok(Sponge {
            chip: self.chip,
            mode,
            state: self.state,
            _marker: PhantomData::default(),
        })
    }
}

impl<
        F: FromUniformBytes<64> + Ord,
        PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
        S: Spec<F, T, RATE>,
        D: Domain<F, RATE>,
        const T: usize,
        const RATE: usize,
    > Sponge<F, PoseidonChip, S, Squeezing<PoseidonChip::Word, RATE>, D, T, RATE>
{
    /// Squeezes an element from the sponge.
    pub fn squeeze(&mut self, mut layouter: impl Layouter<F>) -> Result<AssignedCell<F, F>, Error> {
        loop {
            for entry in self.mode.0.iter_mut() {
                if let Some(inner) = entry.take() {
                    return Ok(inner.into());
                }
            }

            // We've already squeezed out all available elements
            self.mode = poseidon_sponge(
                &self.chip,
                layouter.namespace(|| "PoseidonSponge"),
                &mut self.state,
                None,
            )?;
        }
    }
}

/// A Poseidon hash function, built around a sponge.
#[derive(Debug)]
pub struct Hash<
    F: FromUniformBytes<64> + Ord,
    PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
    S: Spec<F, T, RATE>,
    D: Domain<F, RATE>,
    const T: usize,
    const RATE: usize,
> {
    sponge: Sponge<F, PoseidonChip, S, Absorbing<PaddedWord<F>, RATE>, D, T, RATE>,
}

impl<
        F: FromUniformBytes<64> + Ord,
        PoseidonChip: PoseidonSpongeInstructions<F, S, D, T, RATE>,
        S: Spec<F, T, RATE>,
        D: Domain<F, RATE>,
        const T: usize,
        const RATE: usize,
    > Hash<F, PoseidonChip, S, D, T, RATE>
{
    /// Initializes a new hasher.
    pub fn init(chip: PoseidonChip, layouter: impl Layouter<F>) -> Result<Self, Error> {
        Sponge::new(chip, layouter).map(|sponge| Hash { sponge })
    }
}

impl<
        F: FromUniformBytes<64> + Ord,
        PoseidonChip: PoseidonSpongeInstructions<F, S, ConstantLength<L>, T, RATE>,
        S: Spec<F, T, RATE>,
        const T: usize,
        const RATE: usize,
        const L: usize,
    > Hash<F, PoseidonChip, S, ConstantLength<L>, T, RATE>
{
    /// Hashes the given input.
    pub fn hash(
        mut self,
        mut layouter: impl Layouter<F>,
        message: [AssignedCell<F, F>; L],
    ) -> Result<AssignedCell<F, F>, Error> {
        for (i, value) in message
            .into_iter()
            .map(PaddedWord::Message)
            .chain(<ConstantLength<L> as Domain<F, RATE>>::padding(L).map(PaddedWord::Padding))
            .enumerate()
        {
            self.sponge
                .absorb(layouter.namespace(|| format!("absorb_{i}")), value)?;
        }
        self.sponge
            .finish_absorbing(layouter.namespace(|| "finish absorbing"))?
            .squeeze(layouter.namespace(|| "squeeze"))
    }
}

/// Poseidon hash of two field elements, with a caller-constrained capacity.
///
/// For an iden3-style 2-to-1 hash the sponge state is
/// `[capacity, a, b]`, and the digest is the first state word after one
/// permutation. `capacity` is the domain separator (`0` for MPT / plain
/// `Poseidon(a, b)`).
///
/// This gadget adds **no columns and no gates** of its own: it copies the
/// three state cells into the permutation chip (the same way `SpongeChip`
/// does) and returns the digest cell. The caller is responsible for
/// constraining `capacity` (e.g. to an instance or a constant); otherwise a
/// prover could choose an arbitrary domain.
///
/// The chip can be any [`PermuteChip`], e.g.
/// `Pow5Chip<Fr, 3, 2>` or `SeptidonChip`.
pub fn hash2_with_capacity<F, S, PC>(
    chip: &PC,
    layouter: &mut impl Layouter<F>,
    capacity: AssignedCell<F, F>,
    a: AssignedCell<F, F>,
    b: AssignedCell<F, F>,
) -> Result<AssignedCell<F, F>, Error>
where
    F: FromUniformBytes<64> + Ord,
    S: Spec<F, 3, 2>,
    PC: PermuteChip<F, S, 3, 2>,
{
    let state: State<PC::Word, 3> = [capacity.into(), a.into(), b.into()];
    let out = chip.permute(layouter, &state)?;
    Ok(out[0].clone().into())
}

/// Convenience wrapper over [`hash2_with_capacity`] that binds the capacity
/// cell to `domain` as a circuit constant.
///
/// The circuit must have a constants column, created in `configure` with:
///
/// ```ignore
/// let constants = meta.fixed_column();
/// meta.enable_constant(constants);
/// ```
///
/// `scratch` is any advice column with a free row: the capacity cell is
/// allocated there (one extra cell, no new advice column). The only
/// circuit-level cost is the constants fixed column added in `configure`.
/// The `scratch` column must have equality enabled (`meta.enable_equality`).
///
/// For a variable-length/multi-block sponge use `SpongeChip` instead.
pub fn hash2<F, S, PC>(
    chip: &PC,
    layouter: &mut impl Layouter<F>,
    scratch: Column<Advice>,
    a: AssignedCell<F, F>,
    b: AssignedCell<F, F>,
    domain: F,
) -> Result<AssignedCell<F, F>, Error>
where
    F: FromUniformBytes<64> + Ord,
    S: Spec<F, 3, 2>,
    PC: PermuteChip<F, S, 3, 2>,
{
    let capacity = layouter.assign_region(
        || "poseidon capacity",
        |mut region| region.assign_advice_from_constant(|| "capacity", scratch, 0, domain),
    )?;
    hash2_with_capacity(chip, layouter, capacity, a, b)
}

#[cfg(test)]
mod gadget_tests {
    use super::*;
    use crate::{Bn256Fr as Fr, Hashable};
    use halo2_proofs::circuit::{SimpleFloorPlanner, Value};
    use halo2_proofs::dev::MockProver;
    use halo2_proofs::plonk::{Circuit, Instance};
    use std::marker::PhantomData;

    type Spec = <Fr as Hashable>::SpecType;

    #[derive(Clone)]
    struct Hash2Circuit<PC> {
        a: Value<Fr>,
        b: Value<Fr>,
        domain: Fr,
        _marker: PhantomData<PC>,
    }

    impl<PC> Hash2Circuit<PC> {
        fn new(a: Value<Fr>, b: Value<Fr>, domain: Fr) -> Self {
            Self {
                a,
                b,
                domain,
                _marker: PhantomData,
            }
        }
    }

    impl<PC> Circuit<Fr> for Hash2Circuit<PC>
    where
        PC: PermuteChip<Fr, Spec, 3, 2>,
        PC::Config: Sync,
    {
        type Config = (PC::Config, Column<Advice>, Column<Instance>);
        type FloorPlanner = SimpleFloorPlanner;

        fn without_witnesses(&self) -> Self {
            Self::new(Value::unknown(), Value::unknown(), self.domain)
        }

        fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
            let chip = PC::configure(meta);
            let io = meta.advice_column();
            let instance = meta.instance_column();
            meta.enable_equality(io);
            meta.enable_equality(instance);
            let constants = meta.fixed_column();
            meta.enable_constant(constants);
            (chip, io, instance)
        }

        fn synthesize(
            &self,
            (chip_config, io, instance): Self::Config,
            mut layouter: impl Layouter<Fr>,
        ) -> Result<(), Error> {
            let chip = PC::construct(chip_config);

            let (a, b) = layouter.assign_region(
                || "io",
                |mut region| {
                    let a = region.assign_advice(|| "a", io, 0, || self.a)?;
                    let b = region.assign_advice(|| "b", io, 1, || self.b)?;
                    Ok((a, b))
                },
            )?;

            let digest =
                hash2::<Fr, Spec, PC>(&chip, &mut layouter, io, a.clone(), b.clone(), self.domain)?;

            layouter.constrain_instance(a.cell(), instance, 0)?;
            layouter.constrain_instance(b.cell(), instance, 1)?;
            layouter.constrain_instance(digest.cell(), instance, 2)?;
            Ok(())
        }
    }

    fn check<PC>()
    where
        PC: PermuteChip<Fr, Spec, 3, 2>,
        PC::Config: Sync,
    {
        let a = Fr::from(1u64);
        let b = Fr::from(2u64);

        for domain in [Fr::zero(), Fr::from(42u64)] {
            let expected = Fr::hash_with_domain([a, b], domain);
            let circuit = Hash2Circuit::<PC>::new(Value::known(a), Value::known(b), domain);
            let prover = MockProver::run(6, &circuit, vec![vec![a, b, expected]]).unwrap();
            assert_eq!(prover.verify(), Ok(()));
        }
    }

    #[test]
    fn hash2_matches_native_hash_pow5() {
        check::<Pow5Chip<Fr, 3, 2>>();
    }

    #[test]
    fn hash2_matches_native_hash_septidon() {
        check::<SeptidonChip>();
    }
}
