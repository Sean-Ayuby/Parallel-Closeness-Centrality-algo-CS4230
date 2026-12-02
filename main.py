# mpiexec -n 4 python -u main.py
from random import random
import math
import networkx as nx
import statistics
import time
import heapq
from mpi4py import MPI

with open('output/Results', 'w') as f:
    f.write('output.\n')
with open('output/ClosenessCentrality', 'w') as f:
    f.write('output.\n')

def write_to_file(string,location):
    with open('output/'+ location, 'a') as f:
        f.write(string + '\n')
    print("wrote to file "+location+":" + string)

def get_top_nodes(dictionary, top):
    return heapq.nlargest(top, dictionary, key=lambda x: x[1])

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

#extract dataset for every processor
source = 'dummy_file_for_testing'

#convert to directed network
socialMedia_combined = nx.read_edgelist(source, create_using=nx.DiGraph(), nodetype=int)


#each processor has an array that carries all the calculations gathered
workDone = []

#check if we are running the program with multiple processors
if size > 1:
    #PARALLEL CODE--------------------------------------------------------------------------------------------
    print("rank" + str(rank) + " start")
    if rank == 0:

        # MASTER RANK-----------------------------------------------------------------------------------------
        print("master rank initialized")
        statusMPI = MPI.Status()
        #make a stack to hold all graph nodes
        #so we can remove them later like a to do list
        masterStack = list(socialMedia_combined.nodes())

        while masterStack:
            #pop graph nodes to other processors as a way to distribute work
            nodeSource = masterStack.pop()

            #find a destination for send call from workers sending READY signal
            readyProcessor = comm.recv(source=MPI.ANY_SOURCE, tag=10, status=statusMPI)
            sourceNum = statusMPI.Get_source()

            #send the source node to a processor
            comm.ssend(nodeSource, dest=sourceNum, tag=11)
            print("master rank sent " + str(nodeSource) +" to " + str(sourceNum))

        #request workers to retire(stop searching for work in this case)
        for p in range(size):
            if p > 0:
                comm.ssend("end", dest=p, tag=11)

    else:
        # WORKER RANK------------------------------------------------------------------------------------------
        print("worker rank " + str(rank) + " initialized")
        workerData = 0
        #looping until the program assignment from the master ends
        while workerData != "end":
            #notify master processor that this processor is looking for work
            sendWorkRequest = comm.send("READY", dest=0, tag=10)
            workerData = comm.recv(source=0, tag=11)
            print("worker rank " + str(rank) + " received " + str(workerData))

            if workerData != "end":
                #run Dijkstra to find Closeeness centrality
                workDone.append(dijkstra(socialMedia_combined, workerData))



else:
    #NON PARALLEL CODE-------------------------------------------------------------------------------------------
    print("non parallel code")

#FINALIZING DATA-------------------------------------------------------------------------------------------------
if size > 1:
    processorReport = ''
    # gather all data
    workBasket = comm.gather(workDone, root=0)

    # WORKER RANK------------------------------------------------------------------------------------------------
    if rank != 0:
        # report statistics for workers
        totalTime = time.perf_counter() - startWatch
        processorReport = f"worker rank {rank}  retired with {len(workDone)} nodes processed in {totalTime} seconds"

        #gather to master processor
        processorReports = comm.gather(processorReport, root=0)

    #MASTER RANK-------------------------------------------------------------------------------------------------
    elif rank == 0:
        #send processor stats to results file
        processorReports = comm.gather(processorReport, root=0)
        for r in processorReports:
            write_to_file(r,'Results')

        # clean up workBasket data
        averageArray = []
        rankingArray = []
        for pResult in workBasket:
            for nodeCent in pResult:
                write_to_file(f"node {nodeCent[0]} centrality {nodeCent[1]}",'ClosenessCentrality')
                averageArray.append(nodeCent[1])
                rankingArray.append([nodeCent[0],nodeCent[1]])

        #find average centrality value
        mean_value = statistics.mean(averageArray)
        # adds space int txt file for formatting
        write_to_file('','Results')
        write_to_file("Master rank found the average centrality is " + str(mean_value),'Results')

        # find top 5 values
        write_to_file("top 5 values are:",'Results')
        top_five_nodes = get_top_nodes(rankingArray, 5)
        index = 0
        for i in top_five_nodes:
            index += 1
            write_to_file(f"{index}) node {i[0]} centrality {i[1]}",'Results')

        #adds space int txt file for formatting
        write_to_file('', 'Results')

        #total stats
        totalTime = time.perf_counter() - startWatch
        write_to_file(str(len(averageArray)) + " total nodes processed in " + str(totalTime) + " seconds",'Results')
        write_to_file("within the dataset of " + str(len(list(socialMedia_combined.nodes()))) + " nodes",'Results')
# mpiexec -n 4 python -u main.py