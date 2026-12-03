# mpiexec -n 4 python -u main.py
from random import random
import math
import networkx as nx
import time
import heapq
from mpi4py import MPI
import matplotlib.pyplot as plt

#FILE PARAMETERS-------------------------------------------------------------------------------------------------
#this has the node and centrality values
nodeCentralityFile = 'output/ClosenessCentrality'
#this is for the processor stats
resultFile = 'output/Results'
#this is for the graphs creation location
outputFile = 'output'
#source = 'dummy_file_for_testing'
source = 'facebook_combined.txt'
#source = 'twitter_combined.txt'
#----------------------------------------------------------------------------------------------------------------

def dijkstra(graph, start):

    # Initialize distances and priority queue
    distances = {node: float('inf') for node in graph.nodes()}
    distances[start] = 0    # The starting node has a distance of 0 from itself
    priority_queue = [(0, start)]

    # While there are nodes to process, pop the node with the smallest distance
    while priority_queue:

        # Pop the node with the smallest distance from the priority queue
        current_distance, current_node = heapq.heappop(priority_queue)

        # If the popped distance is greater than the recorded distance, skip processing this node
        if current_distance > distances[current_node]:
            continue

        # Else, for each neighbor of the current node, calculate the distance
        # and update the priority queue if it's smaller than the recorded distance
        for neighbor in graph.neighbors(current_node):
            distance = current_distance + graph[current_node][neighbor].get('weight', 1)
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(priority_queue, (distance, neighbor))

    # Only calculate closeness centrality for reachable nodes (excluding the start node)
    reachable = [
        distance
        for node, distance in distances.items()
        if node != start and distance != math.inf
    ]

    if not reachable:
        return [start, 0.0]

    total_distance = sum(reachable)
    reachable_count = len(reachable) + 1
    node_count = len(graph)

    # Calculate normalized closeness centrality
    centrality = (
        (reachable_count - 1) ** 2
        / ((node_count - 1) * total_distance)
    )

    return [start, centrality]

comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

#keep track of processors start time
startWatch = time.perf_counter()

# only rank 0 can run these functions
if rank == 0:
    with open(resultFile, 'w') as f:
        f.write('output.\n')

    with open(nodeCentralityFile, 'w') as f:
        f.write('output.\n')

    def write_to_file(string, location):
        with open(location, 'a') as f:
            f.write(string + '\n')
        # print("wrote to file "+location+":" + string)


    def refresh_file(location):
        with open(location, 'w') as f:
            f.write('output.\n')
        # print(f"refreshed file {location}:")


    def report_progress(done, total, target):
        percentage_done = round((done / total) * 100, 2)
        refresh_file(target)
        write_to_file(str(percentage_done), target)
        print(f"progress {percentage_done}%:")
        return [time.perf_counter(), percentage_done]


    def graph_rep(c_result, fileName, x_axis_name, y_axis_name, graph_type):
        plt.figure()
        plt.grid(True)
        c_result = c_result
        if graph_type == 'plot':
            x = []
            y = []
            for i in c_result:
                y.append(i[1])
                x.append(i[0])
            plt.plot(x, y, marker='o', linestyle='-', color='blue')
        elif graph_type == 'hist':
            plt.hist(c_result)

        # plt.xscale('log')
        # plt.yscale('log')

        plt.xlabel(x_axis_name)
        plt.ylabel(y_axis_name)
        plt.show(block=False)
        plt.savefig(f'{outputFile}/{fileName}Graph.png', dpi=300)
        plt.close()


    def get_top_nodes(dictionary, top):
        return heapq.nlargest(top, dictionary, key=lambda x: x[1])


#convert to directed network
#facebook is undirected, twitter is directed
graphType = nx.DiGraph()
socialMedia_combined = nx.read_edgelist(source, create_using=graphType, nodetype=int)

if rank == 0:
    #keepTrack of total length for later operations
    totalNodes = len(list(socialMedia_combined.nodes()))
    #so master node can graph time
    timePoints = []

#each processor has an array that carries all the calculations gathered
workDone = []
processorReport = ''

#check if we are running the program with multiple processors
if size > 1:
    #PARALLEL CODE--------------------------------------------------------------------------------------------
    print(f"rank {rank} started working on data")
    if rank == 0:

        # MASTER RANK-----------------------------------------------------------------------------------------
        #print("master rank initialized")

        #this is so we can figure out who sent us a work request laster
        statusMPI = MPI.Status()

        #make a stack to hold all graph nodes
        #so we can remove them later like a to do list
        masterStack = list(socialMedia_combined.nodes())
        #WORK ASSIGNMENT---------------------------------------------------------------------------------------
        #loop until all nodes are processed
        while masterStack:
            #pop graph nodes to other processors as a way to distribute work
            nodeSource = masterStack.pop()

            #find a destination for send call from workers sending READY signal
            readyProcessor = comm.recv(source=MPI.ANY_SOURCE, tag=10, status=statusMPI)
            sourceNum = statusMPI.Get_source()

            #send the source node to a processor
            comm.ssend(nodeSource, dest=sourceNum, tag=11)
            #keep track of progress and graph it later
            #only report progress every 1% (writing the file every node was the bottleneck)
            done = totalNodes - len(masterStack)
            if done % max(1, totalNodes // 100) == 0 or done == totalNodes:
                timePoints.append(report_progress(done, totalNodes, resultFile))
            #print("master rank sent " + str(nodeSource) +" to " + str(sourceNum))

        #request workers to retire(stop searching for work in this case)
        for p in range(size):
            if p > 0:
                comm.ssend("end", dest=p, tag=11)



        # GETTING DATA TO GATHER----------------------------------------------------------------------------------
        workBasket = comm.gather(workDone, root=0)
        processorReports = comm.gather(processorReport, root=0)

        #DATA PROCESSING-----------------------------------------------------------------------------------------

        # send processor stats to results file
        for r in processorReports:
            write_to_file(r, resultFile)

        # free up data from memory
        processorReport = []

        #find average value by adding all nodeCent then dividing by total nodes
        averageValue = 0

        # get all the workBasket data into this array since it is within nested arrays
        rankingArray = []
        #open the file once instead of once per node
        with open(nodeCentralityFile, 'a') as f:
            for pResult in workBasket:
                for nodeCent in pResult:
                    f.write(f"node {nodeCent[0]} centrality {nodeCent[1]}\n")
                    averageValue += nodeCent[1]
                    rankingArray.append([nodeCent[0], nodeCent[1]])

        #free data from memory
        workBasket = []
        tempArray = []
        #graph node centralities
        for i in rankingArray:
            tempArray.append(i[1])

        graph_rep(tempArray, "centralityMeasures", "num of nodes", "centrality","hist")
        tempArray = []
        # find average centrality value
        averageValue = averageValue/totalNodes

        write_to_file("\nMaster rank found the average centrality is " + str(averageValue), resultFile)

        # find top 5 values
        write_to_file("top 5 values are:", resultFile)
        top_five_nodes = get_top_nodes(rankingArray, 5)
        index = 0
        for i in top_five_nodes:
            index += 1
            write_to_file(f"{index}) node {i[0]} centrality {i[1]}", resultFile)

        # total stats
        totalTime = time.perf_counter() - startWatch
        write_to_file(f"\n{len(rankingArray)} total nodes processed in {str(totalTime)} seconds", resultFile)
        write_to_file(f"within the dataset of {str(totalNodes)} nodes", resultFile)

        #graph time
        graph_rep(timePoints, "timeProgress", "time", "progress","plot")
        # free up data from memory
        timePoints = []

    else:
        # WORKER RANK------------------------------------------------------------------------------------------
        def request_work():
            # notify master processor that this processor is looking for work
            send_work_request = comm.send("READY", dest=0, tag=10)
            worker_data = comm.recv(source=0, tag=11)
            return worker_data


        # print("worker rank " + str(rank) + " initialized")

        #get first assignment
        workerData = request_work()

        #looping until the program assignment from the master ends
        while workerData != "end":

            # run Dijkstra to find Closeness centrality
            workDone.append(dijkstra(socialMedia_combined, workerData))
            #find more work
            workerData = request_work()

        #SENDING DATA TO GATHER----------------------------------------------------------------------------------
        # report statistics for workers
        totalTime = time.perf_counter() - startWatch
        processorReport = f"worker rank {rank}  retired with {len(workDone)} nodes processed in {totalTime} seconds"

        #gather to master processor
        workBasket = comm.gather(workDone, root=0)
        processorReports = comm.gather(processorReport, root=0)
else:
    #NON PARALLEL CODE-------------------------------------------------------------------------------------------
    print("non parallel code")


    masterStack = list(socialMedia_combined.nodes())
    while masterStack:
        workDone.append(dijkstra(socialMedia_combined, masterStack.pop()))
        #only report progress every 1% (writing the file every node was the bottleneck)
        done = totalNodes - len(masterStack)
        if done % max(1, totalNodes // 100) == 0 or done == totalNodes:
            timePoints.append(report_progress(done, totalNodes, resultFile))
    averageValue = 0
    rankingArray = []
    #open the file once instead of once per node
    with open(nodeCentralityFile, 'a') as f:
        for nodeCent in workDone:
            f.write(f"node {nodeCent[0]} centrality {nodeCent[1]}\n")
            averageValue += nodeCent[1]
            rankingArray.append([nodeCent[0], nodeCent[1]])

    write_to_file("non parallel code ", resultFile)
    #find average cent
    averageValue = averageValue/totalNodes
    write_to_file("\nThe average centrality is " + str(averageValue), resultFile)

    # find top 5 values
    write_to_file("top 5 values are:", resultFile)
    top_five_nodes = get_top_nodes(workDone, 5)
    index = 0
    for i in top_five_nodes:
        index += 1
        write_to_file(f"{index}) node {i[0]} centrality {i[1]}", resultFile)

    # total stats
    totalTime = time.perf_counter() - startWatch
    write_to_file(f"\n{len(rankingArray)} total nodes processed in {str(totalTime)} seconds", resultFile)
    write_to_file(f"within the dataset of {str(totalNodes)} nodes", resultFile)

    # graph time
    graph_rep(timePoints, "timeProgress", "time", "progress", "plot")
    # free up data from memory
    timePoints = []

# mpiexec -n 4 python -u main.py