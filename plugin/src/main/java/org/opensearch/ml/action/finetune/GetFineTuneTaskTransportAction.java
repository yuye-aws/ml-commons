/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.opensearch.common.xcontent.json.JsonXContent.jsonXContent;
import static org.opensearch.core.xcontent.XContentParserUtils.ensureExpectedToken;
import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;

import org.opensearch.ExceptionsHelper;
import org.opensearch.OpenSearchStatusException;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.get.GetResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.support.HandledTransportAction;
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
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetRequest;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetResponse;
import org.opensearch.ml.utils.TenantAwareHelper;
import org.opensearch.remote.metadata.client.GetDataObjectRequest;
import org.opensearch.remote.metadata.client.GetDataObjectResponse;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.common.SdkClientUtils;
import org.opensearch.search.fetch.subphase.FetchSourceContext;
import org.opensearch.tasks.Task;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

import lombok.extern.log4j.Log4j2;

@Log4j2
public class GetFineTuneTaskTransportAction extends HandledTransportAction<ActionRequest, MLFineTuneTaskGetResponse> {

    private final Client client;
    private final SdkClient sdkClient;
    private final NamedXContentRegistry xContentRegistry;
    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Inject
    public GetFineTuneTaskTransportAction(
        TransportService transportService,
        ActionFilters actionFilters,
        Client client,
        SdkClient sdkClient,
        NamedXContentRegistry xContentRegistry,
        MLFeatureEnabledSetting mlFeatureEnabledSetting
    ) {
        super(MLFineTuneTaskGetAction.NAME, transportService, actionFilters, MLFineTuneTaskGetRequest::new);
        this.client = client;
        this.sdkClient = sdkClient;
        this.xContentRegistry = xContentRegistry;
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    protected void doExecute(Task task, ActionRequest request, ActionListener<MLFineTuneTaskGetResponse> actionListener) {
        MLFineTuneTaskGetRequest getRequest = MLFineTuneTaskGetRequest.fromActionRequest(request);
        String taskId = getRequest.getTaskId();
        String tenantId = getRequest.getTenantId();

        if (!TenantAwareHelper.validateTenantId(mlFeatureEnabledSetting, tenantId, actionListener)) {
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
                    handleThrowable(throwable, taskId, actionListener);
                } else {
                    processResponse(r, taskId, tenantId, actionListener);
                }
            });
        } catch (Exception e) {
            log.error("Failed to get ML fine tune task {}", taskId, e);
            actionListener.onFailure(e);
        }
    }

    private void handleThrowable(Throwable throwable, String taskId, ActionListener<MLFineTuneTaskGetResponse> actionListener) {
        Exception cause = SdkClientUtils.unwrapAndConvertToException(throwable);

        if (ExceptionsHelper.unwrap(cause, IndexNotFoundException.class) != null) {
            log.error("Failed to get fine tune task index", cause);
            actionListener.onFailure(new OpenSearchStatusException("Failed to find fine tune task", RestStatus.NOT_FOUND));
        } else {
            log.error("Failed to get ML fine tune task {}", taskId, cause);
            actionListener.onFailure(cause);
        }
    }

    private void processResponse(
        GetDataObjectResponse response,
        String taskId,
        String tenantId,
        ActionListener<MLFineTuneTaskGetResponse> actionListener
    ) {
        try {
            GetResponse gr = response.getResponse();

            if (gr == null || !gr.isExists()) {
                actionListener.onFailure(new OpenSearchStatusException("Failed to find fine tune task", RestStatus.NOT_FOUND));
                return;
            }

            try (
                XContentParser parser = jsonXContent
                    .createParser(xContentRegistry, LoggingDeprecationHandler.INSTANCE, gr.getSourceAsString())
            ) {
                ensureExpectedToken(XContentParser.Token.START_OBJECT, parser.nextToken(), parser);
                MLFineTuneTask mlFineTuneTask = MLFineTuneTask.parse(parser);
                mlFineTuneTask.setTaskId(taskId);

                if (!TenantAwareHelper
                    .validateTenantResource(mlFeatureEnabledSetting, tenantId, mlFineTuneTask.getTenantId(), actionListener)) {
                    return;
                }

                actionListener.onResponse(MLFineTuneTaskGetResponse.builder().mlFineTuneTask(mlFineTuneTask).build());
            }
        } catch (Exception e) {
            log.error("Failed to parse ML fine tune task {}", taskId, e);
            actionListener.onFailure(e);
        }
    }
}
