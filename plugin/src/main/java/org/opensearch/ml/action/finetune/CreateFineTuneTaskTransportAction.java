/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;

import java.time.Instant;

import org.opensearch.action.ActionRequest;
import org.opensearch.action.index.IndexResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.support.HandledTransportAction;
import org.opensearch.common.inject.Inject;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.core.action.ActionListener;
import org.opensearch.ml.common.MLTaskState;
import org.opensearch.ml.common.finetune.MLFineTuneTask;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateRequest;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateResponse;
import org.opensearch.ml.engine.indices.MLIndicesHandler;
import org.opensearch.ml.utils.TenantAwareHelper;
import org.opensearch.remote.metadata.client.PutDataObjectRequest;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.common.SdkClientUtils;
import org.opensearch.tasks.Task;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

import lombok.extern.log4j.Log4j2;

@Log4j2
public class CreateFineTuneTaskTransportAction extends HandledTransportAction<ActionRequest, MLFineTuneTaskCreateResponse> {

    private final Client client;
    private final SdkClient sdkClient;
    private final MLIndicesHandler mlIndicesHandler;
    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Inject
    public CreateFineTuneTaskTransportAction(
        TransportService transportService,
        ActionFilters actionFilters,
        Client client,
        SdkClient sdkClient,
        MLIndicesHandler mlIndicesHandler,
        MLFeatureEnabledSetting mlFeatureEnabledSetting
    ) {
        super(MLFineTuneTaskCreateAction.NAME, transportService, actionFilters, MLFineTuneTaskCreateRequest::new);
        this.client = client;
        this.sdkClient = sdkClient;
        this.mlIndicesHandler = mlIndicesHandler;
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    protected void doExecute(Task task, ActionRequest request, ActionListener<MLFineTuneTaskCreateResponse> listener) {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest.fromActionRequest(request);
        String tenantId = createRequest.getTenantId();

        if (!TenantAwareHelper.validateTenantId(mlFeatureEnabledSetting, tenantId, listener)) {
            return;
        }

        Instant now = Instant.now();
        MLFineTuneTask fineTuneTask = MLFineTuneTask
            .builder()
            .taskType(createRequest.getTaskType())
            .state(MLTaskState.CREATED)
            .indexName(createRequest.getIndexName())
            .indexId(createRequest.getIndexId())
            .fieldName(createRequest.getFieldName())
            .modelId(createRequest.getModelId())
            .createTime(now)
            .lastUpdateTime(now)
            .tenantId(tenantId)
            .build();

        mlIndicesHandler.initMLFineTuneTaskIndex(ActionListener.wrap(indexCreated -> {
            if (!indexCreated) {
                listener.onFailure(new RuntimeException("No response to create ML fine tune task index"));
                return;
            }
            indexFineTuneTask(fineTuneTask, listener);
        }, e -> {
            log.error("Failed to init ML fine tune task index", e);
            listener.onFailure(e);
        }));
    }

    private void indexFineTuneTask(MLFineTuneTask fineTuneTask, ActionListener<MLFineTuneTaskCreateResponse> listener) {
        try (ThreadContext.StoredContext context = client.threadPool().getThreadContext().stashContext()) {
            sdkClient
                .putDataObjectAsync(
                    PutDataObjectRequest
                        .builder()
                        .tenantId(fineTuneTask.getTenantId())
                        .index(ML_FINE_TUNE_TASK_INDEX)
                        .dataObject(fineTuneTask)
                        .build()
                )
                .whenComplete((r, throwable) -> {
                    context.restore();
                    if (throwable != null) {
                        Exception cause = SdkClientUtils.unwrapAndConvertToException(throwable);
                        log.error("Failed to create ML fine tune task", cause);
                        listener.onFailure(cause);
                    } else {
                        try {
                            IndexResponse indexResponse = r.indexResponse();
                            log.info("Fine tune task created, task id: {}", indexResponse.getId());
                            listener.onResponse(new MLFineTuneTaskCreateResponse(indexResponse.getId()));
                        } catch (Exception e) {
                            listener.onFailure(e);
                        }
                    }
                });
        } catch (Exception e) {
            log.error("Failed to index ML fine tune task", e);
            listener.onFailure(e);
        }
    }
}
