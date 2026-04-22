/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.ERROR_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.LAST_UPDATE_TIME_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.STATE_FIELD;

import java.time.Instant;
import java.util.HashMap;
import java.util.Map;

import org.opensearch.OpenSearchStatusException;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.DocWriteResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.support.HandledTransportAction;
import org.opensearch.action.update.UpdateResponse;
import org.opensearch.common.inject.Inject;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.rest.RestStatus;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateRequest;
import org.opensearch.ml.utils.TenantAwareHelper;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.client.UpdateDataObjectRequest;
import org.opensearch.remote.metadata.client.UpdateDataObjectResponse;
import org.opensearch.remote.metadata.common.SdkClientUtils;
import org.opensearch.tasks.Task;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

import lombok.extern.log4j.Log4j2;

@Log4j2
public class UpdateFineTuneTaskTransportAction extends HandledTransportAction<ActionRequest, UpdateResponse> {

    private final Client client;
    private final SdkClient sdkClient;
    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Inject
    public UpdateFineTuneTaskTransportAction(
        TransportService transportService,
        ActionFilters actionFilters,
        Client client,
        SdkClient sdkClient,
        MLFeatureEnabledSetting mlFeatureEnabledSetting
    ) {
        super(MLFineTuneTaskUpdateAction.NAME, transportService, actionFilters, MLFineTuneTaskUpdateRequest::new);
        this.client = client;
        this.sdkClient = sdkClient;
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    protected void doExecute(Task task, ActionRequest request, ActionListener<UpdateResponse> listener) {
        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest.fromActionRequest(request);
        String taskId = updateRequest.getTaskId();
        String tenantId = updateRequest.getTenantId();

        if (!TenantAwareHelper.validateTenantId(mlFeatureEnabledSetting, tenantId, listener)) {
            return;
        }

        Map<String, Object> updateFields = new HashMap<>();
        if (updateRequest.getState() != null) {
            updateFields.put(STATE_FIELD, updateRequest.getState().name());
        }
        if (updateRequest.getError() != null) {
            updateFields.put(ERROR_FIELD, updateRequest.getError());
        }
        updateFields.put(LAST_UPDATE_TIME_FIELD, Instant.now().toEpochMilli());

        UpdateDataObjectRequest updateDataObjectRequest = UpdateDataObjectRequest
            .builder()
            .index(ML_FINE_TUNE_TASK_INDEX)
            .id(taskId)
            .tenantId(tenantId)
            .dataObject(updateFields)
            .build();

        try (ThreadContext.StoredContext context = client.threadPool().getThreadContext().stashContext()) {
            sdkClient.updateDataObjectAsync(updateDataObjectRequest).whenComplete((r, throwable) -> {
                context.restore();
                handleUpdateResponse(r, throwable, taskId, listener);
            });
        } catch (Exception e) {
            log.error("Failed to update ML fine tune task {}", taskId, e);
            listener.onFailure(e);
        }
    }

    private void handleUpdateResponse(
        UpdateDataObjectResponse response,
        Throwable throwable,
        String taskId,
        ActionListener<UpdateResponse> listener
    ) {
        if (throwable != null) {
            Exception cause = SdkClientUtils.unwrapAndConvertToException(throwable);
            log.error("Failed to update ML fine tune task {}", taskId, cause);
            listener.onFailure(cause);
        } else {
            try {
                UpdateResponse updateResponse = response.updateResponse();
                if (updateResponse == null) {
                    listener
                        .onFailure(
                            new OpenSearchStatusException("Failed to update fine tune task: no response", RestStatus.INTERNAL_SERVER_ERROR)
                        );
                    return;
                }
                if (updateResponse.getResult() != DocWriteResponse.Result.UPDATED) {
                    log.error("Failed to update the fine tune task with ID: {}", taskId);
                    listener.onResponse(updateResponse);
                    return;
                }
                log.info("Successfully updated the fine tune task with ID: {}", taskId);
                listener.onResponse(updateResponse);
            } catch (Exception e) {
                listener.onFailure(e);
            }
        }
    }
}
