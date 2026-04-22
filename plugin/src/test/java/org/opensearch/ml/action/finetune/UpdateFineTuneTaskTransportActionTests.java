/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;

import java.util.Collections;

import org.junit.Before;
import org.junit.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;
import org.opensearch.action.DocWriteResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.update.UpdateResponse;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.index.shard.ShardId;
import org.opensearch.index.IndexNotFoundException;
import org.opensearch.ml.common.MLTaskState;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateRequest;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.client.impl.SdkClientFactory;
import org.opensearch.tasks.Task;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

public class UpdateFineTuneTaskTransportActionTests extends OpenSearchTestCase {

    @Mock
    private Client client;
    SdkClient sdkClient;
    @Mock
    ThreadPool threadPool;
    @Mock
    private TransportService transportService;
    @Mock
    private ActionFilters actionFilters;
    @Mock
    private MLFeatureEnabledSetting mlFeatureEnabledSetting;
    @Mock
    private Task task;
    @Mock
    private ActionListener<UpdateResponse> actionListener;

    private UpdateFineTuneTaskTransportAction updateFineTuneTaskTransportAction;
    ThreadContext threadContext;
    UpdateResponse updateResponse;

    @Before
    public void setup() {
        MockitoAnnotations.openMocks(this);
        sdkClient = SdkClientFactory
            .createSdkClient(client, org.opensearch.core.xcontent.NamedXContentRegistry.EMPTY, Collections.emptyMap());
        updateFineTuneTaskTransportAction = new UpdateFineTuneTaskTransportAction(
            transportService,
            actionFilters,
            client,
            sdkClient,
            mlFeatureEnabledSetting
        );
        Settings settings = Settings.builder().build();
        threadContext = new ThreadContext(settings);
        when(client.threadPool()).thenReturn(threadPool);
        when(threadPool.getThreadContext()).thenReturn(threadContext);

        updateResponse = new UpdateResponse(
            new ShardId(ML_FINE_TUNE_TASK_INDEX, "_na_", 0),
            "test_task_id",
            1,
            0,
            2,
            DocWriteResponse.Result.UPDATED
        );
    }

    @Test
    public void testDoExecute_Success() {
        String taskId = "test_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.COMPLETED)
            .build();

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onResponse(updateResponse);
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<UpdateResponse> argumentCaptor = ArgumentCaptor.forClass(UpdateResponse.class);
        verify(actionListener).onResponse(argumentCaptor.capture());
        assertEquals(DocWriteResponse.Result.UPDATED, argumentCaptor.getValue().getResult());
    }

    @Test
    public void testDoExecute_UpdateFailure() {
        String taskId = "test_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.COMPLETED)
            .build();

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onFailure(new RuntimeException("update failure"));
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    @Test
    public void testDoExecute_UpdateWrongStatus() {
        String taskId = "test_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.COMPLETED)
            .build();

        UpdateResponse wrongResponse = new UpdateResponse(
            new ShardId(ML_FINE_TUNE_TASK_INDEX, "_na_", 0),
            taskId,
            1,
            0,
            2,
            DocWriteResponse.Result.CREATED
        );

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onResponse(wrongResponse);
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<UpdateResponse> argumentCaptor = ArgumentCaptor.forClass(UpdateResponse.class);
        verify(actionListener).onResponse(argumentCaptor.capture());
        assertEquals(DocWriteResponse.Result.CREATED, argumentCaptor.getValue().getResult());
    }

    @Test
    public void testDoExecute_DocumentMissing() {
        String taskId = "non_existent_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.COMPLETED)
            .build();

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onFailure(new RuntimeException("[" + taskId + "]: document missing"));
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    @Test
    public void testDoExecute_IndexNotFound() {
        String taskId = "test_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.COMPLETED)
            .build();

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onFailure(new IndexNotFoundException(ML_FINE_TUNE_TASK_INDEX));
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    @Test
    public void testDoExecute_WithStateAndError() {
        String taskId = "test_task_id";

        MLFineTuneTaskUpdateRequest updateRequest = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .state(MLTaskState.FAILED)
            .error("Insufficient training data")
            .build();

        doAnswer(invocation -> {
            ActionListener<UpdateResponse> listener = invocation.getArgument(1);
            listener.onResponse(updateResponse);
            return null;
        }).when(client).update(any(), any());

        updateFineTuneTaskTransportAction.doExecute(task, updateRequest, actionListener);
        ArgumentCaptor<UpdateResponse> argumentCaptor = ArgumentCaptor.forClass(UpdateResponse.class);
        verify(actionListener).onResponse(argumentCaptor.capture());
        assertEquals(DocWriteResponse.Result.UPDATED, argumentCaptor.getValue().getResult());
    }
}
