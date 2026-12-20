//! Kernel execution environment abstractions for seL4 spin-wait loops.
//!
//! Models seL4's requirement that cores spinning with local interrupts disabled
//! continue polling pending Inter-Processor Interrupts (IPIs) to prevent
//! Translation Lookaside Buffer (TLB) shootdown deadlocks.

/// Callback interface invoked on every iteration of a lock spin-wait loop.
pub trait SpinWaitHook {
    /// Polls pending Inter-Processor Interrupts (IPIs) or records spin iterations.
    fn on_spin(&mut self);
}

/// Zero-Sized Type (ZST) spin hook that emits only a hardware spin-loop hint.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpSpinHook;

impl SpinWaitHook for NoOpSpinHook {
    #[inline(always)]
    fn on_spin(&mut self) {}
}

/// Executes one spin-wait iteration: invokes the kernel IPI hook and yields
/// the hardware pipeline (or yields the Loom scheduler during model checking).
#[inline(always)]
pub fn spin_wait_step<H: SpinWaitHook>(hook: &mut H) {
    hook.on_spin();

    #[cfg(loom)]
    loom::thread::yield_now();

    #[cfg(not(loom))]
    core::hint::spin_loop();
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    struct CountingSpinHook {
        iterations: usize,
    }

    impl SpinWaitHook for CountingSpinHook {
        fn on_spin(&mut self) {
            self.iterations += 1;
        }
    }

    #[test]
    fn no_op_hook_is_zero_sized() {
        assert_eq!(core::mem::size_of::<NoOpSpinHook>(), 0);
    }

    #[test]
    fn spin_wait_step_invokes_ipi_hook_each_iteration() {
        let mut hook = CountingSpinHook { iterations: 0 };
        let mut ready = false;

        while !ready {
            spin_wait_step(&mut hook);
            if hook.iterations == 3 {
                ready = true;
            }
        }

        assert_eq!(hook.iterations, 3);
    }
}
