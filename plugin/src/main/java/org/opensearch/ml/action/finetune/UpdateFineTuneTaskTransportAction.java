/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.opensearch.common.xcontent.json.JsonXContent.jsonXContent;
import static org.opensearch.core.xcontent.XContentParserUtils.ensureExpectedToken;
import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;

import java.time.Instant;

import org.opensearch.ExceptionsHelper;
import org.opensearch.OpenSearchStatusException;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.DocWriteResponse;
import org.opensearch.action.get.GetResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.support.HandledTransportAction;
import org.opensearch.action.update.UpdateResponse;
import org.opensearch.common.inject.Inject;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.common.xcontent.LoggingDeprecationHandler;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.common.Strings;
import org.opensearch.core.rest.RestStatus;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.index.IndexNotFoundException;
import org.opensearch.ml.common.finetune.MLFineTuneTask;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateRequest;
import org.opensearch.ml.utils.TenantAwareHelper;
import org.opensearch.remote.metadata.client.GetDataObjectRequest;
import org.opensearch.remote.metadata.client.GetDataObjectResponse;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.client.UpdateDataObjectRequest;
import org.opensearch.remote.metadata.client.UpdateDataObjectResponse;
import org.opensearch.remote.metadata.common.SdkClientUtils;
import org.opensearch.search.fetch.subphase.FetchSourceContext;
import org.opensearch.tasks.Task;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

import lombok.extern.log4j.Log4j2;

@Log4j2
public class UpdateFineTuneTaskTransportAction extends HandledTransportAction<ActionRequest, UpdateResponse> {

    private final Client client;
    private final SdkClient sdkClient;
    private final NamedXContentRegistry xContentRegistry;
    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Inject
    public UpdateFineTuneTaskTransportAction(
        TransportService transportService,
        ActionFilters actionFilters,
        Client client,
        SdkClient sdkClient,
        NamedXContentRegistry xContentRegistry,
        MLFeatureEnabledSetting mlFeatureEnabledSetting
    ) {
        super(MLFineTuneTaskUpdateAction.NAME, transportService, actionFilters, MLFineTuneTaskUpdateRequest::new);
        this.client = client;
        this.sdkClient = sdkClient;
        this.xContentRegistry = xContentRegistry;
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

        FetchSourceContext fetchSourceContext = new FetchSourceContext(true, Strings.EMPTY_ARRAY, Strings.EMPTY_ARRAY);
        GetDataObjectRequest getDataObjectRequest = GetDataObjectRequest
            .builder()
            .index(ML_FINE_TUNE_TASK_INDEX)
            .id(taskId)
            .tenantId(tenantId)
            .fetchSourceContext(fetchSourceContext)
            .build();

        try (ThreadContext.StoredContext context = client.threadPool().getThreadContext().stashContext()) {
            sdkClient.getDataObjectAsync(getDataObjectRequest).whenComplete((r, throwable) -> {
                context.restore();
                if (throwable != null) {
                    handleGetThrowable(throwable, taskId, listener);
                } else {
                    processGetResponseAndUpdate(r, updateRequest, listener);
                }
            });
        } catch (Exception e) {
            log.error("Failed to update ML fine tune task {}", taskId, e);
            listener.onFailure(e);
        }
    }

    private void handleGetThrowable(Throwable throwable, String taskId, ActionListener<UpdateResponse> listener) {
        Exception cause = SdkClientUtils.unwrapAndConvertToException(throwable);

        if (ExceptionsHelper.unwrap(cause, IndexNotFoundException.class) != null) {
            log.error("Failed to get fine tune task index", cause);
            listener.onFailure(new OpenSearchStatusException("Failed to find fine tune task", RestStatus.NOT_FOUND));
        } else {
            log.error("Failed to get ML fine tune task {}", taskId, cause);
            listener.onFailure(cause);
        }
    }

    private void processGetResponseAndUpdate(
        GetDataObjectResponse response,
        MLFineTuneTaskUpdateRequest updateRequest,
        ActionListener<UpdateResponse> listener
    ) {
        String taskId = updateRequest.getTaskId();
        String tenantId = updateRequest.getTenantId();

        try {
            GetResponse gr = response.getResponse();

            if (gr == null || !gr.isExists()) {
                listener.onFailure(new OpenSearchStatusException("Failed to find fine tune task", RestStatus.NOT_FOUND));
                return;
            }

            try (
                XContentParser parser = jsonXContent
                    .createParser(xContentRegistry, LoggingDeprecationHandler.INSTANCE, gr.getSourceAsString())
            ) {
                ensureExpectedToken(XContentParser.Token.START_OBJECT, parser.nextToken(), parser);
                MLFineTuneTask existingTask = MLFineTuneTask.parse(parser);

                if (!TenantAwareHelper.validateTenantResource(mlFeatureEnabledSetting, tenantId, existingTask.getTenantId(), listener)) {
                    return;
                }

                if (updateRequest.getState() != null) {
                    existingTask.setState(updateRequest.getState());
                }
                if (updateRequest.getError() != null) {
                    existingTask.setError(updateRequest.getError());
                }
                existingTask.setLastUpdateTime(Instant.now());

                UpdateDataObjectRequest updateDataObjectRequest = UpdateDataObjectRequest
                    .builder()
                    .index(ML_FINE_TUNE_TASK_INDEX)
                    .id(taskId)
                    .tenantId(tenantId)
                    .dataObject(existingTask)
                    .build();

                try (ThreadContext.StoredContext innerContext = client.threadPool().getThreadContext().stashContext()) {
                    sdkClient.updateDataObjectAsync(updateDataObjectRequest).whenComplete((r, throwable) -> {
                        innerContext.restore();
                        handleUpdateResponse(r, throwable, taskId, listener);
                    });
                }
            }
        } catch (Exception e) {
            log.error("Failed to parse ML fine tune task {}", taskId, e);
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
