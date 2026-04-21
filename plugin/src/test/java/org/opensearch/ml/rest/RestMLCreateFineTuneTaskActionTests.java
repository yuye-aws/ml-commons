/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.List;
import java.util.Map;

import org.junit.Before;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;
import org.opensearch.common.settings.Settings;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.common.Strings;
import org.opensearch.core.common.bytes.BytesArray;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateRequest;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateResponse;
import org.opensearch.rest.RestChannel;
import org.opensearch.rest.RestHandler;
import org.opensearch.rest.RestRequest;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.test.rest.FakeRestRequest;
import org.opensearch.threadpool.TestThreadPool;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.transport.client.node.NodeClient;

public class RestMLCreateFineTuneTaskActionTests extends OpenSearchTestCase {

    private RestMLCreateFineTuneTaskAction restMLCreateFineTuneTaskAction;

    NodeClient client;
    private ThreadPool threadPool;

    @Mock
    RestChannel channel;

    @Mock
    private MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Before
    public void setup() {
        MockitoAnnotations.openMocks(this);
        when(mlFeatureEnabledSetting.isMultiTenancyEnabled()).thenReturn(false);
        restMLCreateFineTuneTaskAction = new RestMLCreateFineTuneTaskAction(mlFeatureEnabledSetting);

        threadPool = new TestThreadPool(this.getClass().getSimpleName() + "ThreadPool");
        client = spy(new NodeClient(Settings.EMPTY, threadPool));

        doAnswer(invocation -> {
            ActionListener<MLFineTuneTaskCreateResponse> actionListener = invocation.getArgument(2);
            return null;
        }).when(client).execute(eq(MLFineTuneTaskCreateAction.INSTANCE), any(), any());
    }

    @Override
    public void tearDown() throws Exception {
        super.tearDown();
        threadPool.shutdown();
        client.close();
    }

    public void testConstructor() {
        RestMLCreateFineTuneTaskAction action = new RestMLCreateFineTuneTaskAction(mlFeatureEnabledSetting);
        assertNotNull(action);
    }

    public void testGetName() {
        String actionName = restMLCreateFineTuneTaskAction.getName();
        assertFalse(Strings.isNullOrEmpty(actionName));
        assertEquals("ml_create_fine_tune_task_action", actionName);
    }

    public void testRoutes() {
        List<RestHandler.Route> routes = restMLCreateFineTuneTaskAction.routes();
        assertNotNull(routes);
        assertFalse(routes.isEmpty());
        assertEquals(1, routes.size());
        RestHandler.Route route = routes.get(0);
        assertEquals(RestRequest.Method.POST, route.getMethod());
        assertEquals("/_plugins/_ml/fine_tune/tasks", route.getPath());
    }

    public void test_PrepareRequest() throws Exception {
        RestRequest request = getRestRequest();
        restMLCreateFineTuneTaskAction.handleRequest(request, channel, client);

        ArgumentCaptor<MLFineTuneTaskCreateRequest> argumentCaptor = ArgumentCaptor.forClass(MLFineTuneTaskCreateRequest.class);
        verify(client, times(1)).execute(eq(MLFineTuneTaskCreateAction.INSTANCE), argumentCaptor.capture(), any());
        MLFineTuneTaskCreateRequest createRequest = argumentCaptor.getValue();
        assertEquals("test_index", createRequest.getIndexName());
        assertEquals("test_index_id", createRequest.getIndexId());
        assertEquals("test_field", createRequest.getFieldName());
    }

    private RestRequest getRestRequest() {
        String requestBody = "{\"task_type\":\"FINE_TUNE\",\"index_name\":\"test_index\","
            + "\"index_id\":\"test_index_id\",\"field_name\":\"test_field\",\"model_id\":\"test_model\"}";
        return new FakeRestRequest.Builder(NamedXContentRegistry.EMPTY)
            .withMethod(RestRequest.Method.POST)
            .withPath("/_plugins/_ml/fine_tune/tasks")
            .withContent(new BytesArray(requestBody), null)
            .withHeaders(Map.of("Content-Type", List.of("application/json")))
            .build();
    }
}
