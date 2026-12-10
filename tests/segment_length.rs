//! Test with different segment length and jump values.

use std::num::NonZero;

use pelt::Pelt;

/// Known bug where minimum segment length is bigger than jump.
/// <https://github.com/cemsbv/pelt/issues/24>
#[test]
fn segment_length_bigger_than_jump() {
    // Signal with a breakpoint at 15
    let signal: Vec<f64> = (0..30)
        .map(|index| if index < 15 { 0.0 } else { 10.0 })
        .collect();

    // Breakpoints are 10, 15, ...
    let result = Pelt::new()
        .with_minimum_segment_length(NonZero::new(7).expect("Invalid number"))
        .with_jump(NonZero::new(5).expect("Invalid number"))
        .predict(signal.as_slice(), 10.0)
        .expect("Predict failed");

    assert_eq!(result, [15, 30]);
}
