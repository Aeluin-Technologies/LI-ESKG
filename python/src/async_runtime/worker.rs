//! Background worker thread processing execution loop.

use crossbeam_channel::{Receiver, Sender};
use li_workspace::WorkspacePool;

use super::batch_result::NativeBatchResult;
use super::scheduler::{WorkCompletion, WorkItem};
use crate::core::PyResolution;

/// Background thread worker loop processing native runtime observation
/// batches.
pub(super) fn run_execution_worker(
    jobs: Receiver<WorkItem>,
    completions: Sender<WorkCompletion>,
    pool: WorkspacePool,
) {
    while let Ok(item) = jobs.recv() {
        let tickets = item
            .submissions
            .iter()
            .map(|submission| submission.ticket)
            .collect::<Vec<_>>();
        let observations = item
            .submissions
            .iter()
            .map(|submission| submission.observation.envelope.clone())
            .collect::<Vec<_>>();
        let mut runtime = item.state.runtime.lock();
        let result = match runtime.process_batch_pooled(&observations, &pool) {
            Ok(processed) => NativeBatchResult {
                tenant_id: item.tenant.to_string(),
                tickets,
                resolutions: processed
                    .outcomes
                    .iter()
                    .map(PyResolution::from_outcome)
                    .collect(),
                evidence_commit: Some(processed.evidence_commit.version.get()),
                resolution_commit: Some(
                    processed.resolution_commit.version.get(),
                ),
                final_version: Some(processed.final_version.get()),
                error: None,
            },
            Err(error) => {
                let details = item
                    .state
                    .python_providers
                    .iter()
                    .filter_map(|provider| provider.take_error())
                    .collect::<Vec<_>>();
                let diagnostic = if details.is_empty() {
                    error.to_string()
                } else {
                    format!("{error}: {}", details.join("; "))
                };
                NativeBatchResult::error(&item.tenant, tickets, diagnostic)
            },
        };
        drop(runtime);
        if completions
            .send(WorkCompletion {
                tenant: item.tenant,
                result,
            })
            .is_err()
        {
            break;
        }
    }
}
