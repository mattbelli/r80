// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Where the cards of a stage, each served by a thread of its own, settle what they must do alike.

use std::any::Any;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result, ensure};

/// A card's place at the meetings of its stage. All cards come to all meetings, in the same order. Once a card has given
/// up its seat, nobody waits for it: from then on meetings fail for the others.
pub struct Seat {
    card: usize,
    room: Arc<Room>,
}

struct Room {
    table: Mutex<Table>,
    changed: Condvar,
}

#[derive(Default)]
struct Table {
    /// What the cards put on the table so far, one place for each.
    brought: Vec<Option<Box<dyn Any + Send>>>,
    /// All of it, from the last card's arrival until everybody has taken it.
    all: Option<Box<dyn Any + Send>>,
    taken: usize,
    given_up: bool,
}

impl Room {
    fn enter(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until `ready`, or fails if a card that is needed for it has left.
    fn wait<'a>(
        &self,
        mut table: MutexGuard<'a, Table>,
        ready: impl Fn(&Table) -> bool,
    ) -> Result<MutexGuard<'a, Table>> {
        while !ready(&table) {
            ensure!(!table.given_up, "another card of the stage has given up");
            let waited = self.changed.wait(table);
            table = waited.unwrap_or_else(PoisonError::into_inner);
        }
        Ok(table)
    }
}

impl Seat {
    /// Seats for the `cards` cards of a stage, in their order.
    pub fn of_stage(cards: usize) -> Vec<Self> {
        let room = Arc::new(Room {
            table: Mutex::new(Table {
                brought: (0..cards).map(|_| None).collect(),
                ..Table::default()
            }),
            changed: Condvar::new(),
        });
        (0..cards)
            .map(|card| Self {
                card,
                room: Arc::clone(&room),
            })
            .collect()
    }

    pub fn card(&self) -> usize {
        self.card
    }

    pub fn cards(&self) -> usize {
        self.room.enter().brought.len()
    }

    /// Waits for all cards and returns what they brought, in their order.
    pub fn meet<T: Clone + Send + 'static>(&self, mine: T) -> Result<Vec<T>> {
        let room = &*self.room;
        // The meeting before is over when everybody has taken what came of it.
        let mut table = room.wait(room.enter(), |t| t.all.is_none())?;
        table.brought[self.card] = Some(Box::new(mine));
        if table.brought.iter().all(Option::is_some) {
            let brought = table.brought.iter_mut().map(|place| {
                let thing = place.take()?.downcast::<T>().ok()?;
                Some(*thing)
            });
            let all: Option<Vec<T>> = brought.collect();
            table.all = Some(Box::new(all));
            table.taken = 0;
            room.changed.notify_all();
        }
        let mut table = room.wait(table, |t| t.all.is_some())?;
        let all = table
            .all
            .as_ref()
            .and_then(|all| all.downcast_ref::<Option<Vec<T>>>())
            .cloned();
        table.taken += 1;
        if table.taken == table.brought.len() {
            table.all = None;
            room.changed.notify_all();
        }
        all.flatten()
            .context("the cards of a stage are at different places in their work")
    }

    /// Whether every card did its part. Fails on all of them if it did not work out on any.
    pub fn agree(&self, mine: Result<()>) -> Result<()> {
        let all = self.meet(mine.is_ok())?;
        mine?;
        ensure!(all.into_iter().all(|ok| ok), "it failed on another card");
        Ok(())
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.room.enter().given_up = true;
        self.room.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// Runs `work` for each of `cards` cards on a thread of its own.
    fn on_cards<T: Send>(cards: usize, work: impl Fn(Seat) -> T + Sync) -> Vec<T> {
        thread::scope(|scope| {
            let work = &work;
            let threads: Vec<_> = Seat::of_stage(cards)
                .into_iter()
                .map(|seat| scope.spawn(move || work(seat)))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        })
    }

    #[test]
    fn everybody_gets_what_all_brought_in_every_meeting() {
        const ROUNDS: usize = 300;
        let seen = on_cards(3, |seat| {
            assert_eq!(seat.cards(), 3);
            (0..ROUNDS)
                .map(|round| {
                    // One card is always late, a different one every time.
                    if round % 3 == seat.card() {
                        thread::yield_now();
                    }
                    if round % 2 == 0 {
                        seat.meet(10 * round + seat.card()).unwrap()
                    } else {
                        let words = seat.meet(format!("{round} {}", seat.card())).unwrap();
                        assert_eq!(words[2], format!("{round} 2"));
                        vec![words.len()]
                    }
                })
                .collect::<Vec<_>>()
        });
        for rounds in seen {
            assert_eq!(rounds[4], [40, 41, 42]);
            assert_eq!(rounds[5], [3]);
            assert_eq!(rounds[298], [2980, 2981, 2982]);
        }
        let alone = &Seat::of_stage(1)[0];
        assert_eq!(alone.meet("x").unwrap(), ["x"]);
    }

    #[test]
    fn a_failure_on_one_card_is_one_for_all() {
        let results = on_cards(3, |seat| {
            (0..200)
                .map(|round| {
                    let mine = if seat.card() == 1 && round == 100 {
                        Err(anyhow::anyhow!("a copy failed"))
                    } else {
                        Ok(())
                    };
                    seat.agree(mine).is_ok()
                })
                .collect::<Vec<_>>()
        });
        let expected: Vec<bool> = (0..200).map(|round| round != 100).collect();
        assert_eq!(results, [expected.clone(), expected.clone(), expected]);
    }

    #[test]
    fn nobody_waits_for_a_card_that_gave_up() {
        let results = on_cards(3, |seat| {
            let first = seat.meet(seat.card()).map(|all| all.len());
            if seat.card() == 1 {
                return (first.unwrap(), String::new());
            }
            (first.unwrap(), seat.meet(0).unwrap_err().to_string())
        });
        for (card, (first, second)) in results.into_iter().enumerate() {
            assert_eq!(first, 3);
            assert_eq!(second.is_empty(), card == 1);
            assert!(card == 1 || second.contains("given up"), "{second}");
        }
    }

    #[test]
    fn cards_that_bring_different_things_are_told() {
        let results = on_cards(2, |seat| match seat.card() {
            0 => seat.meet(1u8).is_err(),
            _ => seat.meet("one").is_err(),
        });
        assert_eq!(results, [true, true]);
    }
}
