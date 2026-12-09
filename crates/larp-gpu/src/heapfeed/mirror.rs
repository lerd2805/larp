//! What the fed heap's card buffer holds, as the feed queued it, kept on
//! the CPU so that an announcement sends only the bytes that changed.
//!
//! The title announces whole ranges it wrote (cache write-backs, released
//! transient pages), and most of their bytes are those it wrote there the
//! time before: in one run about 76% of 26.5 MB a frame (84% of the
//! write-backs, 66% of the transient releases). Every byte announced went
//! up the bus, which on a narrow link (an eGPU on four PCIe 3.0 lanes) is
//! what the graphics queue waits for.
//!
//! The mirror holds, per 4 KiB page of the heap, the bytes last queued
//! there and which [`GRAIN`]-byte runs of them it knows. A page is made the
//! first time a copy into it is queued; the first fill of the heap is not
//! kept, so a run is known only once an announcement has sent it. Copies
//! are queued in the order their bytes are taken (one lock, [`super::Feed`])
//! and the copy queue runs them in that order, so a known run is what the
//! card buffer holds once the copies queued so far have run, and every
//! submission after them waits for them.
//!
//! But for what the card writes itself. Shaders and copies that write the
//! fed heap ([`super::card_writes`]) mark their pages: a marked page is
//! never trusted again and goes up whole whenever it is announced, as
//! before this mirror.

/// Bytes compared at a time; what an announcement sends is whole runs of
/// these that differ (the edges of the announcement aside).
pub(super) const GRAIN: usize = 64;
/// Bytes of a page of the mirror.
pub(super) const PAGE: usize = 4096;
/// Changed runs at most this many bytes apart are sent as one copy, the
/// unchanged bytes between them included: fewer, larger copies.
pub(super) const JOIN: usize = 512;

const GRAINS: usize = PAGE / GRAIN;
const _: () = assert!(GRAINS == 64, "a page's known runs are one u64");

struct Page {
    bytes: Box<[u8; PAGE]>,
    /// Bit `i`: run `i` of the page is known.
    known: u64,
}

/// The heap's pages, by their number from the heap's start.
pub(super) struct Mirror {
    pages: Vec<Option<Box<Page>>>,
    /// Pages made, for the report.
    made: usize,
}

impl Mirror {
    /// A mirror of a heap of `len` bytes, knowing nothing yet.
    pub(super) fn new(len: usize) -> Mirror {
        let mut pages = Vec::new();
        pages.resize_with(len.div_ceil(PAGE), || None);
        Mirror { pages, made: 0 }
    }

    /// Pages made so far, and their bytes.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.made, self.made * PAGE)
    }

    /// Whether `bytes`, at heap offset `at` inside one run, are what the
    /// mirror knows there.
    fn same(&self, at: usize, bytes: &[u8], marked: &impl Fn(usize) -> bool) -> bool {
        let page = at / PAGE;
        if marked(page) {
            return false;
        }
        let Some(Some(p)) = self.pages.get(page) else { return false };
        let within = at % PAGE;
        p.known & (1 << (within / GRAIN)) != 0 && p.bytes[within..within + bytes.len()] == *bytes
    }

    /// The ranges of `now`, the bytes at heap offset `at`, to send: as
    /// `[from, to)` heap offsets, in order, apart by more than [`JOIN`].
    /// `marked(page)`: the card wrote page `page`.
    pub(super) fn changed(
        &self,
        at: usize,
        now: &[u8],
        marked: &impl Fn(usize) -> bool,
        spans: &mut Vec<(usize, usize)>,
    ) {
        let end = at + now.len();
        let mut open: Option<(usize, usize)> = None;
        let mut grain = at - at % GRAIN;
        while grain < end {
            let (a, b) = (grain.max(at), (grain + GRAIN).min(end));
            if !self.same(a, &now[a - at..b - at], marked) {
                match &mut open {
                    Some((_, to)) if a - *to <= JOIN => *to = b,
                    _ => {
                        if let Some(span) = open.replace((a, b)) {
                            spans.push(span);
                        }
                    }
                }
            }
            grain += GRAIN;
        }
        if let Some(span) = open {
            spans.push(span);
        }
    }

    /// Heap offsets `[from, to)` may hold other bytes than the mirror's
    /// (the card writes there): what it knows of them is forgotten. A run
    /// in part inside is forgotten whole.
    pub(super) fn forget(&mut self, from: usize, to: usize) {
        let mut at = from;
        while at < to {
            let page = at / PAGE;
            let end = ((page + 1) * PAGE).min(to);
            let (a, b) = (at % PAGE, end - page * PAGE);
            if let Some(slot) = self.pages.get_mut(page) {
                if a == 0 && b == PAGE {
                    if slot.take().is_some() {
                        self.made -= 1;
                    }
                } else if let Some(p) = slot {
                    for run in a / GRAIN..b.div_ceil(GRAIN) {
                        p.known &= !(1 << run);
                    }
                }
            }
            at = end;
        }
    }

    /// `bytes` were queued at heap offset `at`: the mirror holds them. A run
    /// they cover whole is known from now on; a run they cover in part keeps
    /// what it was (known, it is still right with these bytes in it).
    /// Pages the card wrote are not kept.
    pub(super) fn record(&mut self, at: usize, bytes: &[u8], marked: &impl Fn(usize) -> bool) {
        let end = at + bytes.len();
        let mut from = at;
        while from < end {
            let page = from / PAGE;
            let to = ((page + 1) * PAGE).min(end);
            if !marked(page)
                && let Some(slot) = self.pages.get_mut(page)
            {
                let p = slot.get_or_insert_with(|| {
                    self.made += 1;
                    Box::new(Page { bytes: Box::new([0; PAGE]), known: 0 })
                });
                let (a, b) = (from % PAGE, to - page * PAGE);
                p.bytes[a..b].copy_from_slice(&bytes[from - at..to - at]);
                // The runs inside [a, b) whole.
                let (first, last) = (a.div_ceil(GRAIN), b / GRAIN);
                for run in first..last {
                    p.known |= 1 << run;
                }
            }
            from = to;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: usize) -> bool {
        false
    }

    fn changed(m: &Mirror, at: usize, now: &[u8], marked: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
        let mut spans = Vec::new();
        m.changed(at, now, &marked, &mut spans);
        spans
    }

    #[test]
    fn nothing_known_sends_all() {
        let m = Mirror::new(4 * PAGE);
        let now = vec![1u8; 3 * PAGE];
        assert_eq!(changed(&m, 100, &now, none), vec![(100, 100 + 3 * PAGE)]);
    }

    #[test]
    fn the_same_bytes_again_send_nothing() {
        let mut m = Mirror::new(4 * PAGE);
        let now: Vec<u8> = (0..2 * PAGE).map(|i| i as u8).collect();
        m.record(0, &now, &none);
        assert!(changed(&m, 0, &now, none).is_empty());
        // A part of it, unaligned, too.
        assert!(changed(&m, 70, &now[70..1000], none).is_empty());
    }

    #[test]
    fn one_changed_byte_sends_its_run() {
        let mut m = Mirror::new(2 * PAGE);
        let mut now = vec![5u8; PAGE];
        m.record(0, &now, &none);
        now[200] = 6;
        assert_eq!(changed(&m, 0, &now, none), vec![(192, 256)]);
    }

    #[test]
    fn near_changes_join_and_far_ones_do_not() {
        let mut m = Mirror::new(2 * PAGE);
        let mut now = vec![0u8; 2 * PAGE];
        m.record(0, &now, &none);
        now[0] = 1; // run [0, 64)
        now[64 + JOIN] = 1; // run starting JOIN past the first one's end: joined
        now[PAGE + 10] = 1; // far: its own
        let spans = changed(&m, 0, &now, none);
        assert_eq!(spans, vec![(0, 128 + JOIN), (PAGE, PAGE + 64)]);
    }

    #[test]
    fn a_page_the_card_wrote_is_always_sent() {
        let mut m = Mirror::new(2 * PAGE);
        let now = vec![9u8; 2 * PAGE];
        m.record(0, &now, &none);
        assert_eq!(changed(&m, 0, &now, |p| p == 1), vec![(PAGE, 2 * PAGE)]);
        // And not kept.
        let mut m = Mirror::new(2 * PAGE);
        m.record(0, &now, &|p| p == 0);
        assert_eq!(m.size().0, 1);
        assert_eq!(changed(&m, 0, &now, none), vec![(0, PAGE)]);
    }

    #[test]
    fn a_run_covered_in_part_is_not_known() {
        let mut m = Mirror::new(PAGE);
        let now = vec![3u8; 100];
        // [10, 110): run 0 and run 1 in part only.
        m.record(10, &now, &none);
        assert_eq!(changed(&m, 10, &now, none), vec![(10, 110)]);
        // Known whole afterwards, the part kept stays known.
        let whole = vec![3u8; 128];
        m.record(0, &whole, &none);
        assert!(changed(&m, 0, &whole, none).is_empty());
        let mut again = whole.clone();
        again[100] = 4;
        m.record(90, &again[90..110], &none);
        assert!(changed(&m, 0, &again, none).is_empty());
    }

    #[test]
    fn forgotten_ranges_are_sent_again() {
        let mut m = Mirror::new(3 * PAGE);
        let now = vec![2u8; 3 * PAGE];
        m.record(0, &now, &none);
        // Page 1 whole, and [2 * PAGE + 100, 2 * PAGE + 130): runs 1 and 2 of page 2.
        m.forget(PAGE, 2 * PAGE);
        m.forget(2 * PAGE + 100, 2 * PAGE + 130);
        assert_eq!(m.size().0, 2);
        assert_eq!(changed(&m, 0, &now, none), vec![(PAGE, 2 * PAGE + 192)]);
        // Sent again, known again.
        m.record(PAGE, &now[PAGE..2 * PAGE + 192], &none);
        assert!(changed(&m, 0, &now, none).is_empty());
    }

    #[test]
    fn edges_out_of_the_heap_are_left_alone() {
        let mut m = Mirror::new(PAGE);
        let now = vec![1u8; 2 * PAGE];
        // Past the last page: nothing kept there, nothing panics.
        m.record(0, &now, &none);
        assert_eq!(m.size().0, 1);
    }
}
